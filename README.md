This is the official repository for the SPEEDY paper, which will be presented at 2027 Design, Automation and Test in Europe Conference in Dresden, Germany. See [Citation](#citation) for how to cite it

## Getting started
This is a repo to demonstrate the optimization platform mentioned in the SPEEDY paper. AnalogGym amplifiers using our customized PCells derived from Cadence's gpdk045 PDK are demonstrated.

This repo requires Python 3.14. To create the Python environment, we recommend using conda with our environment setup `environment.yml`, which installs Python 3.14 and all required packages. Please type the following command under the home directory of this repo.
```
conda env create -f environment.yml
```

Besides, we also provide essential template files: `.bashrc`, `.cdsinit`, `.cdsenv`, `cds.lib.core`.
- `.bashrc`: Please set up your paths for where you install your Virtuoso (`CDS_INST_DIR`), Spectre (`SPECTRE_HOME`), and where to run simulations (`SPECTRE_SIM_DIR`). Recommended version: Virtuoso 23.1, Spectre 24.1
- `.cdsinit`: We have helped you load the essential SKILL scripts for you

`.bashrc` ships with blanks, and every one of them must be filled in before anything will run. The file has a setup checklist at the top and each line to edit is marked with `# <-- SET THIS`. In particular:
- **License setup**: the template is empty. Add whatever license-server settings your site requires for Virtuoso and Spectre. Without them `spectremdl` starts but cannot check out a license, and every simulation fails
- **`CDS_INST_DIR` / `SPECTRE_HOME`**: the `PATH` entries at the bottom of `.bashrc` are built from these, so leaving them empty means `spectremdl` is never found and all simulations fail
- **`SPECTRE_SIM_DIR`**: must point at a writable scratch directory with room for simulation data. `ckts/<projName>/ckt.yaml` sets `sim_dir` to `${SPECTRE_SIM_DIR}/<projName>`, so if it is empty the path collapses to `/<projName>` and the run stops with `PermissionError: [Errno 13]` trying to create a directory at the filesystem root

If your site needs extra setup such as a job scheduler, put it in `.bashrc_patch` and uncomment the `source .bashrc_patch` line at the bottom of `.bashrc`. That file is gitignored. Because it is sourced after the `PATH` setup, it cannot be used for `CDS_INST_DIR` or `SPECTRE_HOME`

Don't forget to source `.bashrc` to get started
```
source .bashrc
```

## Converting an optimization task from Virtuoso to optimization scripts
Our SPEEDY platform run simulations by SpectreMDL

According to the official *SpectreMDL User Guide and Reference*, SpectreMDL only supports the following common analyses: ac, dc, tran, noise, sp, and stb

The following shows a general flow to convert the Virtuoso ADE Explorer/Assembler setup to optimization scripts. We have provided 4 optimization tasks, DFCFC1, DFCFC2, NMCF, and NMCNR ready for optimization

1. Make sure your ADE Explorer/Assembler selects the testbench schematics that include your DUTs. In those testbench schematics, please make sure at least one DUT has the instance name of "I0"
2. Click your ADE Explorer/Assembler. Then go to Virtuoso CIW, type our developed command: `extCreateAll( <projName> )`, where `<projName>` is the project name (string type) you want to create under the `ckts/` folder
3. Under the `ckts/` directory, you should a new folder called `<projName>` where it stores `run_orig/dut.scs`, `run_orig/des.scs`, `run_orig/<tb>.scs`, `run_orig/<tb>.sh`, `run_orig/<tb>.mdl`, `des.csv`, and `ckt.yaml`. Note that `run_orig/<tb>.scs`, `run_orig/<tb>.sh`, `run_orig/<tb>.mdl` can be multiple files based on number of tests/corner you define in your ADE Explorer/Assembler
4. We also provide other options in case you only want to convert some of them.
    - If you want to delete the whole folder and create a new one, type `extCreateAll( <projName> ?clean t )`
    - If you don't need `run_orig/dut.scs`, type `extCreateAll( <projName> ?dut nil )`
    - If you don't need `run_orig/des.scs` and `des.csv`, type `extCreateAll( <projName> ?des nil )`
    - If you don't need `run_orig/<tb>.scs` and `run_orig/<tb>.sh`, type `extCreateAll( <projName> ?tb nil )`
    - If you don't need `run_orig/<tb>.mdl`, type `extCreateAll( <projName> ?mdl nil )`
    - If you don't need `run_orig/ckt.yaml`, type `extCreateAll( <projName> ?yaml nil )`
    - Note that the key options can be any combinations. For example, if you don't need `run_orig/<tb>.scs`, `run_orig/<tb>.sh`, and `run_orig/<tb>.mdl`, type `extCreateAll( <projName> ?tb nil ?mdl nil )`
5. Modify your MDL files (`<tb>.mdl`) to meet the format for our SPEEDY platform. We have provided some example commands (commented)
6. After setting up your MDL files, you can debug your simulation scripts by going to the `ckts/<projName>/run_orig/` directory and type the following command. It should create a `result/` folder and the measured results are stored in `result/<tb>.measure`. Delete `result/` if you no longer need it
7. Use the following command under the repo's home directory to create the `meas.csv` template
```
python scripts/platform/create_meas.py ckts/<projName>/ckt.yaml
```
8. After you modify the generated `meas.csv`, you are ready to run the optimization command

## Run optimization
We will go through the details of DFCFC1 as an example

1. The DFCFC1 optimization task is stored under `ckts/DFCFC1_AnalogGym`
2. In `ckt.yaml`, you can set up which simulation directory or des/meas CSVs for optimization
3. In `des.yaml`, you can set up the normalization and search range by setting min/max_value and min/max_search. Also, init_value is for DDPG [4] and SAC [6] since they require initial states. If you don't want to specify the design range, you can also use pcell and pcell_param to call the default, which is stored in `pdk/gpdk045_ext.yaml` and `pdk/analogLib.yaml`
4. In `meas.yaml`, we support linear/logarithmic (lin/log) normalization method (norm_method) with a specified coefficient (norm_coef). For example,
    - If norm_method is lin and norm_coef is 1 for performance variable *y*, it creates 1 * *y*
    - If norm_method is log and norm_coef is 0.05 for performance variable *y*, it creates 0.05 * log<sub>10</sub>*y*

5. In `meas.yaml`, the optimize column further defines which direction for optimization. You can use spec_value to set up hard constraints and obj_base_value for the optimization objective baseline
6. The `run_orig` folder stores the simulation SpectreMDL scripts. Make sure the MDL scripts can generate the variable names that `meas.csv` can capture
7. After setting up the circuit, go back to the repo and configure the hyperparamters for different algorithms. For example, if you plan to use SPEEDY, configure `optimizers/speedy.yaml`
8. You're all set! Simply type the command below to run your optimization. The result will be stored according to the sim_dir you configured in your `ckt.yaml`
```
python scripts/optimize.py pdk/gpdk045_ext.yaml ckts/DFCFC1_AnalogGym/ckt.yaml optimizers/speedy.yaml
```

```
python scripts/optimize.py pdk/gpdk045_ext.yaml ckts/DFCFC1_AnalogGym/ckt.yaml optimizers/maopt.yaml
```

and so on

## Available optimizers
Each optimizer is a YAML file under `optimizers/` paired with an agent under `python_packages/agents/`. Swap the third argument of `scripts/optimize.py` to switch algorithms

| Optimizer | Config | Reference |
| --- | --- | --- |
| SPEEDY | `optimizers/speedy.yaml` | This work |
| MA-Opt | `optimizers/maopt.yaml` | [1] |
| DNN-Opt | `optimizers/maopt.yaml` * | [2] |
| qLogEI | `optimizers/qlogei.yaml` | [3] |
| DDPG | `optimizers/ddpg.yaml` | [4] |
| TD3 | `optimizers/td3.yaml` | [5] |
| SAC | `optimizers/sac.yaml` | [6] |
| PPO | `optimizers/ppo.yaml` | [7] |
| MBPO | `optimizers/mbpo.yaml` | [8] |
| CPN | `optimizers/cpn.yaml` | [9] |

\* DNN-Opt [2] shares the MA-Opt [1] agent. To run it, set `num_parallel: 1` and `actor_param.num_actor: 1` in `optimizers/maopt.yaml`

For the algorithms behind each baseline, please refer to the corresponding references in our manuscript. They are listed under [References](#references)

Notes on the baselines:
- Parallel exploration (`num_parallel`) is SPEEDY's contribution, so the off-policy RL baselines (DDPG [4], TD3 [5], SAC [6], MBPO [8]) run one design per iteration. PPO [7] keeps its batching because it is on-policy and collects a batch of rollouts by construction
- `max_iter` is not equal across optimizers. The budgets are set against how expensive each algorithm is per iteration, so do not expect an equal simulation count
- CPN [9] requires the `tabpfn` package, which is already included in `environment.yml`. It is the only optimizer that needs it
    - Different from the original CPN work [9], we uses the updated TabPFN v3 model, so `tabpfn` is pinned to `8.5.0` in `environment.yml`
    - See the original repo link for more details: https://github.com/PriorLabs/TabPFN

## Citation
If you use this repo, please cite our paper below. The entry will be updated once the IEEE Xplore link is available
```bibtex
@inproceedings{yao_speedy_2026,
    address = {Dresden, Germany},
    title = {{SPEEDY}: Single-Step {RL} Framework for Efficient Analog Circuit Sizing Optimization},
    booktitle = {2027 {Design}, {Automation} and {Test} in {Europe} {Conference} and {Exhibition} ({DATE})},
    author = {Yao, Chun-Yen and Wu, Chun-Yen and Guarrera, Matteo and Chu, Dinh-Bao and Luo, Qihao and Liaw, Sasan and Venkatraman, Aarthi and Sangiovanni-Vincentelli, Alberto and Nuzzo, Pierluigi and Muller, Rikky},
    month = mar,
    year = {2027},
}
```

## References
[1] Y. Choi, M. Choi, K. Lee, and S. Kang, "MA-Opt: Reinforcement learning-based analog circuit optimization using multi-actors," in *2023 Design, Automation and Test in Europe Conference and Exhibition (DATE)*, Antwerp, Belgium, Apr. 2023.

[2] A. F. Budak, P. Bhansali, B. Liu, N. Sun, D. Z. Pan, and C. V. Kashyap, "DNN-Opt: An RL inspired optimization for analog circuit sizing using deep neural networks," in *2021 58th ACM/IEEE Design Automation Conference (DAC)*, San Francisco, CA, USA, Dec. 2021.

[3] S. Ament, S. Daulton, D. Eriksson, M. Balandat, and E. Bakshy, "Unexpected improvements to expected improvement for Bayesian optimization," in *Advances in Neural Information Processing Systems (NeurIPS)*, New Orleans, LA, USA, Dec. 2023.

[4] T. P. Lillicrap *et al.*, "Continuous control with deep reinforcement learning," in *International Conference on Learning Representations (ICLR)*, San Juan, Puerto Rico, 2016.

[5] S. Fujimoto, H. van Hoof, and D. Meger, "Addressing function approximation error in actor-critic methods," in *Proceedings of the 35th International Conference on Machine Learning (ICML)*, Stockholm, Sweden, Jul. 2018, pp. 1587–1596.

[6] T. Haarnoja, A. Zhou, P. Abbeel, and S. Levine, "Soft actor-critic: Off-policy maximum entropy deep reinforcement learning with a stochastic actor," in *Proceedings of the 35th International Conference on Machine Learning (ICML)*, Stockholm, Sweden, Jul. 2018, pp. 1861–1870.

[7] J. Schulman, F. Wolski, P. Dhariwal, A. Radford, and O. Klimov, "Proximal policy optimization algorithms," *arXiv preprint arXiv:1707.06347*, 2017.

[8] M. Janner, J. Fu, M. Zhang, and S. Levine, "When to trust your model: Model-based policy optimization," in *Proceedings of the 33rd International Conference on Neural Information Processing Systems (NeurIPS)*, Red Hook, NY, USA, Dec. 2019, pp. 12519–12530.

[9] Z. Liu, K. Huang, Q. Mei, and Y. Hu, "Exploiting function-family structure in analog circuit optimization," in *2026 63rd ACM/IEEE Design Automation Conference (DAC)*, Long Beach, CA, USA, Jul. 2026.
