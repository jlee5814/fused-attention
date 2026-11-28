# Does a 4 bit KV cache make decode attention faster or slower?

Design note for a variant of `fused-attention`'s decode kernel that reads K and V
stored at 4.5 bits per value. Baseline read at commit `1e2fb76`.

## The question

Decode streams the whole KV cache once per token and reuses nothing, so its cost
is tied to bytes read. Storing the cache in 4 bits cuts those bytes by 3.6x and
adds work to unpack them. Which effect wins, at which cache lengths, and why?

SGLang PR 52070 stores KV this way and says its attention kernel is "dequant
bound and somewhat slower per call", with no number. This experiment puts a
number on the same trade in a kernel small enough to explain fully.

## What the baseline does (from `csrc/decode.cuh`)

- One warp per (batch x head, split) block. Grid (BH, 16), so 2,048 one warp
  blocks at BH = 128.
- Lane `i` owns elements `i, i+32, i+64, i+96` of every vector (`dpl = d/32`).
- Per key: load `d` BF16 values of K, 5 warp shuffles to sum the dot product,
  two `expf`, then load `d` BF16 values of V and update `acc`.
- Bytes per key at d = 128: 256 (K) + 256 (V) = 512.
- A second kernel combines the 16 partials per head.

Two facts in the report matter here:

1. Best achieved bandwidth is 0.58 TB/s, 29% of the A100's 2.0 TB/s.
2. A fixed cost per key (shuffles and two `expf`) is why d = 64 is slower than
   d = 128.

So the baseline is not pinned on the memory ceiling. It is limited partly by how
many loads are in flight and partly by work per key. That shapes the prediction.

## Prediction, written down before measuring

At the current shapes the 4 bit kernel will be slower or about equal: it removes
bytes from a kernel that is not saturating bandwidth, and adds work per element
to a kernel already paying a fixed cost per key.

It should gain as the cache grows past what the L2 cache holds, and it should
gain more once the fixed cost per key is reduced, because then bytes are a
larger share of the time. A crossover length, if one exists, is the result.

A result that would surprise me: 4 bit faster at S_kv = 512, or slower at every
length up to 65,536.

## The record (`kv4.py`, tested on CPU)

One vector of `d` elements:

    [0, d/2)            d E2M1 codes, two per byte, even element in the low nibble
    [d/2, d/2 + d/16)   one E4M3 scale per block of 16 consecutive elements

d = 128: 72 bytes against 256. Per key, K and V: 144 against 512.

It follows the NVFP4 rule from 52070: scale = e4m3(max(amax/6, 2^-9)), codes
round to nearest with ties to even. Scales are in block order, with none of that
PR's interleave, which exists for another kernel's loader.

## The kernel variant

Keep: split KV, the online softmax, the scratch layout and the combine kernel.
Only the partials kernel changes.

**Lane mapping.** Lane `i` owns elements `[4i, 4i+4)` at d = 128 (`[2i, 2i+2)`
at d = 64), no longer the strided `i + 32r`. Each lane then reads one `uint16`
(one `uint8` at d = 64) holding exactly its own codes, and the warp's 32 loads
cover the 64 nibble bytes with no gaps. `qreg` must load q in the same order.

**Scales.** A block of 16 elements is 4 adjacent lanes, so lane `i` uses scale
byte `i / 4`. Eight distinct bytes per key at d = 128, read by groups of 4 lanes.

**Decoding a code without a table.** Twice the magnitudes are
{0, 1, 2, 3, 4, 6, 8, 12}, which fit in 4 bits each:

    mag2 = (0xC8643210u >> (4 * (code & 7))) & 0xF;     // 2 x |value|
    val  = (code & 8) ? -(float)mag2 : (float)mag2;

**Decoding a scale.** The A100 has no FP8 type. Use a 256 entry float table of
E4M3 values (`kv4.e4m3_table()`), passed in as a small device array. It is 1 KB
and stays in cache. Fold the 0.5 from `mag2` into the table.

**Apply the scale once per lane, not once per element.** All of a lane's
elements share one block, so:

    part = scale * (q0*val0 + q1*val1 + q2*val2 + q3*val3);        // K
    ps   = p * scale_v;  acc[r] = acc[r] * alpha + ps * val_r;     // V

One extra multiply per lane per key for K and one for V.

**Record order in memory: a choice to test.** Either two arrays (all K records,
all V records), as the baseline has, or one array with K and V of the same key
adjacent, 144 bytes per key in one stream. Build the first; the second is a
cheap follow up and a real layout question.

## Correctness

- Test against `kv4.attention_reference_kv4`, which unpacks the same bytes in
  PyTorch and runs two pass attention. Same 1e-2 gate as the existing tests.
  This checks the kernel, not the format.
- Report error against the unquantised reference separately. On random Gaussian
  data the format alone gives about 9.5% relative error per value. That number
  says nothing about model quality; that is a different experiment.
- Edge cases to include: an all zero block (scale floors at 2^-9), a block with
  one large outlier, and "-0" codes (sign bit set on magnitude 0), which the
  packer produces for small negative inputs.
- The failure to fear is the one in the report: a wrong offset that reads the
  right number of bytes in the wrong layout. Test d = 64 and d = 128, and a key
  count that is not a multiple of the split size.

## Measurement plan

**Shapes.** The five decode shapes, plus S_kv = 16,384 and 65,536 at d = 128.
Lower BATCH if memory runs short, and record it.

Sizes at BH = 128, d = 128, to read against the GPU's L2 cache:

| S_kv | BF16 | 4 bit |
|---:|---:|---:|
| 512 | 34 MB | 9 MB |
| 4,096 | 268 MB | 76 MB |
| 16,384 | 1.07 GB | 302 MB |
| 65,536 | 4.29 GB | 1.21 GB |

At S_kv = 512 either format may sit largely in L2 (40 MB on the A100, to be
confirmed), so that row measures the cache, not HBM.

**Four builds, so the cost can be split without a profiler.** Same trick as the
softmax stub in the report:

| Build | Loads | Unpack | Softmax | Tells you |
|---|---|---|---|---|
| A | BF16 | none | yes | baseline |
| B | BF16 | none | stub | cost of streaming 512 B per key alone |
| C | 4 bit | yes | yes | the variant |
| D | 4 bit | yes | stub | streaming 144 B per key plus unpack |

A minus B and C minus D give the softmax share in each. D against B is bytes
saved against unpack added, with the fixed cost removed.

**Metrics per shape and build.** Latency (min of 50), keys per second, and
bandwidth counted in stored bytes. Report bandwidth both ways for C: stored
bytes per second and the BF16 bytes they stand for.

**Split count.** Sweep it again for the 4 bit build. The optimum of 16 was found
for 512 byte keys and may move.

## Profiler plan (`ncu`)

Learn it on build A first, where the answer is already known from the report.

    ncu --list-sections
    ncu --set full -k regex:decode_partials --launch-skip 20 --launch-count 1 \
        -o decode_A python -m bench.one_shape --skv 4096 --d 128
    ncu --import decode_A.ncu-rep --page details

Build with `-lineinfo` added to the nvcc flags in `setup.py` so source counters
map to lines of `decode.cuh`.

What to read, and the question each section answers:

| Section | Question |
|---|---|
| GPU Speed Of Light Throughput | Is the kernel nearer the compute or the memory ceiling? |
| Memory Workload Analysis | Bytes per second from DRAM, and L1 and L2 hit rates. Confirms the L2 suspicion at S_kv = 512 |
| Occupancy | Warps resident per SM against the maximum. 2,048 one warp blocks over the A100's SMs is roughly 19 per SM, well under the limit |
| Warp State Statistics | Why warps are stalled. Waiting on memory against waiting on the math units is the direct answer to "bandwidth bound or work bound" |
| Source Counters | Which lines of the loop the samples land on |

The section and flag names are from memory. Confirm with `ncu --list-sections`
and `ncu --help` on the pod before relying on them.

**Risk: `ncu` may not run in a rented container.** It needs performance counter
access that some hosts withhold. Check in the first five minutes. If it fails,
the four builds above still split the cost, which is how the June report did it.

## Who writes what

| You | Scaffolding I can draft |
|---|---|
| The 4 bit partials kernel and its stub builds | `kv4.py` (done): pack, unpack, reference, E4M3 table |
| The lane mapping and scale handling decisions | Tests for the variant and the edge cases |
| Reading the profile and the four build table | `bench/one_shape.py`, the shape and split sweeps, the CSV |
| The write up | Bindings and `ops.py` entry for a second kernel |

## What this does and does not show

- It shows the trade in one scalar decode kernel on an A100. The decode path
  uses no tensor cores, so the lack of FP8 or FP4 tensor cores on this GPU does
  not matter here.
- It does not reproduce 52070. That kernel expands records to E4M3 inside a
  different attention implementation on Blackwell. A result here supports or
  questions the direction of its claim, not its size.
- Random data says nothing about accuracy in a model.

## Small things noticed while reading the baseline

Not part of this experiment; listed so they are not lost.

- `rsqrtf((float)d)` is inside the key loop. The compiler probably hoists it;
  worth confirming in the profile.
- All 32 lanes compute the same two `expf` per key. That is the fixed cost the
  report names.
- `H` is passed to both kernels and unused.
- `qreg[4]` and `acc[4]` cap d at 128; d must be a multiple of 32.

## Stopping rule

Done when there is one table (seven shapes by four builds), the split sweep for
the 4 bit build, and one page saying where the time goes and why. If the result
matches the prediction, that is still the result.
