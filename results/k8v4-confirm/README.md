# k8v4 confirmation run on an A100

tools/pod_k8v4_confirm.sh ran on an A100-SXM4-80GB on 2026-12-07, against c621fe8 (env.txt). All 108 k8v4 tests passed, including test_both_key_decoders_give_identical_output on its first GPU run (tests.log).

Build E at d = 128 over three repeats, from summary.txt:
```
Build E, d = 128, us over three repeats (min / median / max)
   Skv | decoder | n |      min   median      max |   E/A   E/C
  2048 |   table | 3 |    115.6    115.8    116.0 |  0.90  1.16
  2048 |     bit | 3 |    102.0    102.1    103.0 |  0.79  1.03
  4096 |   table | 3 |    195.2    195.4    195.8 |  0.85  1.14
  4096 |     bit | 3 |    175.0    175.6    176.3 |  0.77  1.02
 16384 |   table | 3 |    570.8    570.8    571.1 |  0.80  1.17
 16384 |     bit | 3 |    513.9    516.2    519.7 |  0.72  1.06
 65536 |   table | 3 |   2047.7   2047.7   2047.8 |  0.77  1.17
 65536 |     bit | 3 |   1859.0   1864.6   1881.2 |  0.71  1.07
```

Caveat: build G (the stub) with the bit decoder at d = 128 and unroll 8 is slower than the full kernel, 2585 against 1882 us at 65,536 keys (sweep_stubs.log, one run). resusage.txt shows that variant compiled to 32 registers where the other unroll 8 variants use 40. The cause is not confirmed. Do not use G as a floor for that combination.
