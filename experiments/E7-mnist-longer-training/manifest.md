# E7 completed-run artifacts

- Job `8101277`; scheduler `failed=0`, `exit_status=0`.
- Clean executed commit `2d5420278c8771573443e9b896babc99cc99ebbc`.
- Outcome: `development_no_eligible_duration_guidance`.
- [Generated summary](summary.md): copied from `reports/e7-mnist-longer-training.md`,
  produced by committed `guidance_benchmark.mnist_duration.render_duration`.
- Scheduler start/end: 2026-10-14 15:41:30/16:07:50 EDT; 1,580 seconds.
- Host/GPU: `scc-203` / `Tesla V100-SXM2-16GB`; one allocated GPU.

Both 100-epoch histories, all six exact EMA snapshots and all 18 unguided
units verified against recorded hashes. All six guidance grids skipped;
no confirmation artifacts exist. No model calls or dataset/archive reads
were used to record these results. Official tests remain untouched.
Full metrics, paired duration changes, variance, seed IDs, input/model/source
hashes and resolved configuration remain in the ignored report and unit records.

## Artifact hashes

| File | SHA-256 |
|---|---|
| `reports/e7-mnist-longer-training.json` | `be17ccee7cdaf0469b5d598cefb8887efdc6e43c5d613affd2f7f151a480df72` |
| `reports/e7-mnist-longer-training.md` | `c6de6d2d61642d60365a3378cee88e751c08bbaff4fcd9ff6f7f8dead8b320c6` |
| `runs/grmd-e7.o8101277` | `7924073bd4849ce66de4eb0c8ac464e7a029b2ed17c3020e6c0e2ade635288b0` |
| `results/E7-mnist-longer-training/grids/development-diffusion-e100-unguided.png` | `f4e5a7fc6822abbda7d946c0d93b873c0ab58d58f26560e2596d95f49437fa98` |
| `results/E7-mnist-longer-training/grids/development-diffusion-e20-unguided.png` | `cd2a769afeb86f9fab50055ef8a6929e4525a5d48a194c8728fad96721327f5e` |
| `results/E7-mnist-longer-training/grids/development-diffusion-e50-unguided.png` | `e19afa231b10e5c00a810053821cdd17d0cf6232de4cbc0fffb9960bd29e4cf9` |
| `results/E7-mnist-longer-training/grids/development-flow-e100-unguided.png` | `4d6fa10a7da6408a8f4376f4d33a6b6be7fbb6e03160a76d72c8661fc78b1e3b` |
| `results/E7-mnist-longer-training/grids/development-flow-e20-unguided.png` | `0c555be1c4762b2ab88c9b8ae0e32a2c09d46c7a5d4ec6a73a9f72fbb9b42f9f` |
| `results/E7-mnist-longer-training/grids/development-flow-e50-unguided.png` | `05552490e953932aa5b26acec6e05ae3326b4d321dffd31160c2a84fce10ea18` |
| `results/E7-mnist-longer-training/models/diffusion-epoch-100.pt` | `7b706cd216b4473e85ffa23e752febca61d9c80c3b4ba1dda0951d9fc5be047e` |
| `results/E7-mnist-longer-training/models/diffusion-epoch-20.pt` | `71471dadf4bd2bbd5f6416a219c039075f1c5e8126e1cb59a78ed091e3ac5d7c` |
| `results/E7-mnist-longer-training/models/diffusion-epoch-50.pt` | `c7af8fc4861a2ed71d232de05130b749c67eccf5628e708acc607335b3143631` |
| `results/E7-mnist-longer-training/models/diffusion-recovery.pt` | `a3b30040ff142f952136e033bdd174b5fddda289da32f0261e04db0fa45413b9` |
| `results/E7-mnist-longer-training/models/diffusion-training.json` | `b7099dae9291818ea5b3ccdeb3f6ab842d5f7522bc70c1edd47f7fce2d6aaf95` |
| `results/E7-mnist-longer-training/models/flow-epoch-100.pt` | `67cdd8df8a83db79721a5ff5c80e2b033612bd8f1c693b33f4c3449f548efae1` |
| `results/E7-mnist-longer-training/models/flow-epoch-20.pt` | `adc0643fe93158a083b19db648d12b7247b60cf1fedfd17142e16b7e77506ee3` |
| `results/E7-mnist-longer-training/models/flow-epoch-50.pt` | `914691e9d84db4daa6edbcdeb58be24b0311f3a05eb124457d838872b7bb7d5e` |
| `results/E7-mnist-longer-training/models/flow-recovery.pt` | `d2663b58f0a28f756cae8ac17703c5650c93ed3c66ba167dda3911916eed2a9f` |
| `results/E7-mnist-longer-training/models/flow-training.json` | `bc1c5f2d951c4d52bc579b03603f112116226a7d3f024251d5e50060c87244c8` |
| `results/E7-mnist-longer-training/run.json` | `19813edf2dbdc89471791516664318109358b43c971823890a8902736d9b7b60` |
| `results/E7-mnist-longer-training/selection.json` | `d9b854420e075924d90d2c5fe13f80f0050e3b3243eec7ea877e0de68f9feaa5` |
| `results/E7-mnist-longer-training/units/development-diffusion-e100-unguided-131.json` | `1e1e44d2725facb0952226a4ec2ab886823412e8cce4618b5d3d041a29e0c239` |
| `results/E7-mnist-longer-training/units/development-diffusion-e100-unguided-131.npz` | `d69d73f13006afc86c6cd129fdb892ebf85c4e626e157857bc1d540b934e7fe0` |
| `results/E7-mnist-longer-training/units/development-diffusion-e100-unguided-137.json` | `95bd060412d60ccc20a6b98c1730d10aa8fac16be29075dcea52b819a17a6e6e` |
| `results/E7-mnist-longer-training/units/development-diffusion-e100-unguided-137.npz` | `6bf921be7e08bbfca89ad9dfbf497399aab3e7d94ed12e2da85bfa7a80dc701f` |
| `results/E7-mnist-longer-training/units/development-diffusion-e100-unguided-139.json` | `a32c061994312744e1d4d54e493daa542d0f399c387e5c8db4edfb2f46a8f4db` |
| `results/E7-mnist-longer-training/units/development-diffusion-e100-unguided-139.npz` | `eb28f11667489e4988cfb52014b9c000380a4ec39ed46834f6db98cd3d5a2230` |
| `results/E7-mnist-longer-training/units/development-diffusion-e20-unguided-131.json` | `bf9c2134860bd0550e5493e2a737d220bccb525893b6066497acabe7307e9be6` |
| `results/E7-mnist-longer-training/units/development-diffusion-e20-unguided-131.npz` | `332c368a74e336cdd3be12664d0bd1ef9deafe9907f1f22aafc5c606415bd16c` |
| `results/E7-mnist-longer-training/units/development-diffusion-e20-unguided-137.json` | `50dd048a94c229bef7bf4711628e67d8e933a926f9001412c140bd6ff4a332bf` |
| `results/E7-mnist-longer-training/units/development-diffusion-e20-unguided-137.npz` | `14287b9e87c520ac8a76e22d6673daf3b510b92076f08537cb389574a2b5a766` |
| `results/E7-mnist-longer-training/units/development-diffusion-e20-unguided-139.json` | `e41d462a7ebdfb7f68099c2aa53f4f0b9b65ea5050b8e704720ab86500427443` |
| `results/E7-mnist-longer-training/units/development-diffusion-e20-unguided-139.npz` | `886ce06e295f99cc0d209068908d7885b8b267b7b6896b195fabc1cdac4e61c8` |
| `results/E7-mnist-longer-training/units/development-diffusion-e50-unguided-131.json` | `24eb2af893488bb4f404e9e1b116e3bf43dbb640930740b0ff09195edd04c128` |
| `results/E7-mnist-longer-training/units/development-diffusion-e50-unguided-131.npz` | `c156589236f5f4fbbb6b95fbae509d9323ef790c1ffbdd277bb5f6e28542933e` |
| `results/E7-mnist-longer-training/units/development-diffusion-e50-unguided-137.json` | `a4dad20fde03f4ea9c49b10e28530168be511220dd30de1adc2f6cc33b4e8e10` |
| `results/E7-mnist-longer-training/units/development-diffusion-e50-unguided-137.npz` | `fee300b836c28c7f6955370167adddd03290da15b2e71c677ba5f6b0fa3fb5af` |
| `results/E7-mnist-longer-training/units/development-diffusion-e50-unguided-139.json` | `1a4f90441caed99183fecd1e7b23dfa8ace4994658be22200fda95deebd717bb` |
| `results/E7-mnist-longer-training/units/development-diffusion-e50-unguided-139.npz` | `df1bf122a34ae969df47e2d5fdf95f6038bb2b9d3c9831dce36fb76cba442f3b` |
| `results/E7-mnist-longer-training/units/development-flow-e100-unguided-131.json` | `0e937663345b6eb677192e938576de576706988ef26c0f414ac72a25b2c5f6d4` |
| `results/E7-mnist-longer-training/units/development-flow-e100-unguided-131.npz` | `e77223ef54b89e55bbec95536717365d267ac3f7b96b9711b3bf352f03651cb6` |
| `results/E7-mnist-longer-training/units/development-flow-e100-unguided-137.json` | `c43a23613635761887da06f5f545766b34a2889dfb47dca38f0a8fbd222a8d03` |
| `results/E7-mnist-longer-training/units/development-flow-e100-unguided-137.npz` | `f1a90f61be28e57c19fa7bc73f5dec53b75a0ebeff061611a33a0d59f1f0ee52` |
| `results/E7-mnist-longer-training/units/development-flow-e100-unguided-139.json` | `632f1428ca2397d03cb029f103851b92e16dec5dcb7d28a9f7de923108b3fcf1` |
| `results/E7-mnist-longer-training/units/development-flow-e100-unguided-139.npz` | `aa25b3c6037c150e20e00793e514d4edc3498a06477a501529127679c67e4dee` |
| `results/E7-mnist-longer-training/units/development-flow-e20-unguided-131.json` | `f413c53b8343e7d00b7505352a2d39f4bc913979a7724dc7035a7eb8a83d9b8b` |
| `results/E7-mnist-longer-training/units/development-flow-e20-unguided-131.npz` | `96da7fb52cfdfcdb0a6ba64b606b731b6caaeb1d53498872bc980cf4819a58df` |
| `results/E7-mnist-longer-training/units/development-flow-e20-unguided-137.json` | `580aab1651535aa61ad5d402ca35410896f42051bacfcb395ad5e61b8c873fc0` |
| `results/E7-mnist-longer-training/units/development-flow-e20-unguided-137.npz` | `162405688f64cb909713f9651ffa79285a90a3bf5f3210ee800cb7f1a31a7468` |
| `results/E7-mnist-longer-training/units/development-flow-e20-unguided-139.json` | `84cec65d98f1b7a1f3076ddeee420041f4412c03f1072105d9c78710cd10b440` |
| `results/E7-mnist-longer-training/units/development-flow-e20-unguided-139.npz` | `af9672b8aaa87a6c5a3bf53708cd303edfb2a47b6cec16f5029cec9455182ae3` |
| `results/E7-mnist-longer-training/units/development-flow-e50-unguided-131.json` | `69434dfe107c54f2969da8ff2facbc5c4ddb52271d52a5dbc52d5dc7f9bec945` |
| `results/E7-mnist-longer-training/units/development-flow-e50-unguided-131.npz` | `b302db7d1f4a4decebe3f2ff9cd78203b9c8925e6df3bef29e8686df3febf9db` |
| `results/E7-mnist-longer-training/units/development-flow-e50-unguided-137.json` | `ed64dd37776380c4a4510e7e3ea83802d28c3d7cfd7a79d816bea2e302f47309` |
| `results/E7-mnist-longer-training/units/development-flow-e50-unguided-137.npz` | `e7852a6083a35193385cb9c54552f90db53e22437b03846648a3cda1fb559fc2` |
| `results/E7-mnist-longer-training/units/development-flow-e50-unguided-139.json` | `f3bb9988ce45a4ed1270514457dda202c135a62be298e249da967a29fee25348` |
| `results/E7-mnist-longer-training/units/development-flow-e50-unguided-139.npz` | `caae6172ead992c33fd37b38a782d8fcf6ebcd2f96cc72e419c6f13105540c7b` |
