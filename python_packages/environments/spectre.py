import math, os, shutil, time
from pathlib import Path
from datetime import datetime, timedelta
import asyncio, aioshutil, aiofiles
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml_ext
from virtuoso import Var, Virtuoso
from tabulate import tabulate, SEPARATING_LINE


torch.set_num_threads(4)


class Reward(nn.Module):
    def _map_optimize(self, optimize, which_value):
        if pd.isna(optimize) or pd.isna(which_value):
            return 0.0
        if optimize == 'maximize':
            return 1.0
        if optimize == 'minimize':
            return -1.0
        raise ValueError(f"Spectre: Error! Invalid 'optimize': '{optimize}'!")
    
    def _norm_meas_method(self, x, method, coef):
        if pd.isna(x):
            return 0.0
        if method == 'lin':
            return float(Var(x) * coef)
        if method == 'log':
            return float(math.log10(Var(x)) * coef)
        raise ValueError(f"Spectre: Error! Invalid 'norm_method': '{method}'!")
    
    def __init__(self, meas_df):
        super(Reward, self).__init__()

        norm_coef_np = meas_df['norm_coef'].to_numpy().astype(float)
        spec_value_np = meas_df['spec_value'].to_numpy()
        obj_base_value_np = meas_df['obj_base_value'].to_numpy()
        norm_method_np = meas_df['norm_method'].to_numpy()
        
        spec_coef_np = np.vectorize(self._map_optimize)(meas_df['optimize'], meas_df['spec_value']) # -1, 0, 1
        obj_base_coef_np = np.vectorize(self._map_optimize)(meas_df['optimize'], meas_df['obj_base_value']) # -1, 0, 1

        self.register_buffer('spec_coef', torch.from_numpy(spec_coef_np).float())
        self.register_buffer('obj_base_coef', torch.from_numpy(obj_base_coef_np).float())        

        # Vectorized normalization
        norm_spec_np = np.vectorize(self._norm_meas_method)(spec_value_np, norm_method_np, norm_coef_np)
        norm_obj_base_np = np.vectorize(self._norm_meas_method)(obj_base_value_np, norm_method_np, norm_coef_np)
        
        self.register_buffer('norm_spec', torch.from_numpy(norm_spec_np).float())
        self.register_buffer('norm_obj_base', torch.from_numpy(norm_obj_base_np).float())
        return

    def forward(self, performance):
        spec_penalty = torch.clamp(self.spec_coef * (performance - self.norm_spec), max=0.0)
        obj_reward = torch.clamp(self.obj_base_coef * (performance - self.norm_obj_base), min=0.0)
        
        total_penalty = torch.sum(spec_penalty, dim=1)
        total_reward = torch.sum(obj_reward, dim=1)
        
        return torch.where(total_penalty < 0, total_penalty, total_reward)


class Spectre(object):
    def __init__(self, tech_yaml, ckt_yaml):
        self.tech_yaml = tech_yaml
        self.ckt_yaml = ckt_yaml
        self.analogLib_yaml = yaml_ext.file_load("pdk/analogLib.yaml")

        self.des_df = self.load_des_csv(f"{self.ckt_yaml['src_dir']}/{self.ckt_yaml['des_csv']}")
        self.meas_df = self.load_meas_csv(f"{self.ckt_yaml['src_dir']}/{self.ckt_yaml['meas_csv']}")
        
        self.reward_module = Reward(self.meas_df)

        self.create_sim_dir(self.ckt_yaml['sim_dir'])

        # Avoid running redundant simulations when reset
        self.reset_init()
        return

    def __getattribute__(self, name):
        try:
            if name == 'des_size':
                return len(self.des_df.index)
            elif name == 'meas_size':
                return len(self.meas_df.index)
            elif name == 'act_size':
                return self.des_size
            elif name == 'obs_size':
                return self.meas_size
            else:
                return super().__getattribute__(name)
        except AttributeError:
            raise

    # Design
    def load_des_csv(self, csv_file):
        df = pd.read_csv(f"{csv_file}", dtype=str)
        
        for row in df.itertuples():
            # Check name
            if pd.isna(row.name):
                raise ValueError(f"Spectre: Error! Undefined name exists!")
            
            # Set up min_value max_value
            if pd.isna(row.pcell): # To handle res, cap, idc, etc.
                if pd.isna(row.min_value) or pd.isna(row.max_value):
                    raise ValueError(f"Spectre: Error! Cannot find 'min_value/max_value' of parameter '{row.name}'!")
            else:
                isTech = False
                isAnalogLib = False
                try:
                    pcell_cfg = self.tech_yaml['tech_lib_dict'][row.pcell]
                    isTech = True
                except KeyError:
                    try:
                        pcell_cfg = self.tech_yaml['tech_pcell_dict'][row.pcell]
                        isTech = True
                    except KeyError:
                        try:
                            pcell_cfg = self.analogLib_yaml['tech_pcell_dict'][row.pcell]
                            isAnalogLib = True
                        except KeyError:
                            raise KeyError(f"Spectre: Error! pCell {row.pcell} was not found!")
                    
                if isTech:
                    if row.pcell_param == 'l':
                        min_def_value = f"{pcell_cfg['l_rng'][0]}"
                        max_def_value = f"{pcell_cfg['l_rng'][1]}"
                    elif row.pcell_param == 'w':
                        min_def_value = f"{Var(pcell_cfg['fw_rng'][0]) * Var(pcell_cfg['nf_rng'][0])}"
                        max_def_value = f"{Var(pcell_cfg['fw_rng'][1]) * Var(pcell_cfg['nf_rng'][1])}"
                    elif row.pcell_param == 'multi':
                        min_def_value = f"{pcell_cfg['multi_rng'][0]}"
                        max_def_value = f"{pcell_cfg['multi_rng'][1]}"
                    else:
                        raise ValueError(f"Spectre: Error! Invalid 'pcell_param': '{row.pcell_param}'!")
                if isAnalogLib:
                    if not pd.isna(row.pcell_param):
                        raise ValueError(f"Spectre: Error! Invalid 'pcell_param': '{row.pcell_param}'!")
                    min_def_value = f"{Var(pcell_cfg['min_value'])}"
                    max_def_value = f"{Var(pcell_cfg['max_value'])}"
                
                # Validation logic
                if pd.isna(row.min_value):
                    df.at[row.Index, 'min_value'] = min_def_value
                else:
                    if Var(row.min_value) < Var(min_def_value):
                        raise ValueError(f"Spectre: Error! 'min_value': '{row.min_value}' < default: '{min_def_value}'!")
                
                if pd.isna(row.max_value):
                    df.at[row.Index, 'max_value'] = max_def_value
                else:
                    if Var(row.max_value) > Var(max_def_value):
                        raise ValueError(f"Spectre: Error! 'max_value': '{row.max_value}' > default: '{max_def_value}'!")
        
        # Set up min_search max_search (Similar logic update)            
        for row in df.itertuples():
            if pd.isna(row.min_search):
                df.at[row.Index, 'min_search'] = df.at[row.Index, 'min_value']
            if pd.isna(row.max_search):
                df.at[row.Index, 'max_search'] = df.at[row.Index, 'max_value']
        
        # Set up init_value
        for row in df.itertuples():
            if pd.isna(row.init_value):
                if pd.isna(row.pcell):
                    df.at[row.Index, 'init_value'] = row.min_search
                else:
                    mapping = {'l': 'l_def_value', 'w': 'w_def_value', 'multi': 'multi_def_value'}
                    df.at[row.Index, 'init_value'] = f"{pcell_cfg[mapping[row.pcell_param]]}"
        return df

    def _pcell_cb(self, x, mos, param=""):
        if pd.isna(mos):
            return x
        tech_grid_size = Var(self.tech_yaml['tech_grid_size'])
        isTech = False
        isAnalogLib = False
        try:
            pcell_cfg = self.tech_yaml['tech_lib_dict'][mos]
            isTech = True
        except KeyError:
            try:
                pcell_cfg = self.tech_yaml['tech_pcell_dict'][mos]
                isTech = True
            except KeyError:
                try:
                    pcell_cfg = self.analogLib_yaml['tech_pcell_dict'][mos]
                    isAnalogLib = True
                except KeyError:
                    raise KeyError(f"Spectre: Error! pCell {mos} was not found!")

        if isTech:
            if param == 'l':
                ret_val = Var(round(Var(x) / tech_grid_size)) * tech_grid_size
                return np.clip(ret_val, Var(pcell_cfg['l_rng'][0]), Var(pcell_cfg['l_rng'][1])) 
            if param == 'w':
                fw_th = Var(pcell_cfg['fw_th'])
                nf_lst = pcell_cfg['nf_lst']
                for nf_val in nf_lst:
                    nf = round(Var(nf_val))
                    if x <= fw_th * nf or nf_val == nf_lst[-1]:
                        ret_val = Var(round(Var(x) / nf / tech_grid_size)) * tech_grid_size
                        ret_val = np.clip(ret_val, Var(pcell_cfg['fw_rng'][0]), Var(pcell_cfg['fw_rng'][1]))
                        return ret_val * nf
            if param == 'multi':
                ret_val = round(Var(x))
                return np.clip(ret_val, round(Var(pcell_cfg['multi_rng'][0])), round(Var(pcell_cfg['multi_rng'][1])))
        if isAnalogLib:
            return np.clip(Var(x), Var(pcell_cfg['min_value']), Var(pcell_cfg['max_value']))

    def norm_des(self, in_arr):
        # Uses self.des_size and min_value keys
        num_des = in_arr.shape[0]
        min_arr = np.vectorize(Var)(np.tile(self.des_df['min_value'].to_numpy().reshape(1,-1), (num_des, 1))).astype(float)
        max_arr = np.vectorize(Var)(np.tile(self.des_df['max_value'].to_numpy().reshape(1,-1), (num_des, 1))).astype(float)
        out_arr = np.log((in_arr/min_arr).astype(float)) / np.log((max_arr/min_arr).astype(float)) * 2 - 1
        return np.clip(out_arr, -1, 1)

    def denorm_des(self, in_arr):
        num_des = in_arr.shape[0]
        min_arr = np.vectorize(Var)(np.tile(self.des_df['min_value'].to_numpy().reshape(1,-1), (num_des, 1))).astype(float)
        max_arr = np.vectorize(Var)(np.tile(self.des_df['max_value'].to_numpy().reshape(1,-1), (num_des, 1))).astype(float)
        out_arr = min_arr * np.power(max_arr / min_arr, (in_arr + 1) / 2)
        
        pcell_arr = np.tile(self.des_df['pcell'].to_numpy().reshape(1,-1), (num_des, 1))
        pcell_param_arr = np.tile(self.des_df['pcell_param'].to_numpy().reshape(1,-1), (num_des, 1))
        return np.vectorize(Var)(np.vectorize(self._pcell_cb)(out_arr, pcell_arr, pcell_param_arr))

    def get_init_des(self):
        out_arr = np.vectorize(Var)(self.des_df['init_value'].to_numpy().reshape(1,-1))
        return np.vectorize(Var)(np.vectorize(self._pcell_cb)(out_arr, self.des_df['pcell'].to_numpy(), self.des_df['pcell_param'].to_numpy()))

    def get_norm_search(self):
        in_arr = np.vectorize(Var)(np.array([self.des_df['min_search'].to_numpy(), self.des_df['max_search'].to_numpy()]))
        out_arr = self.norm_des(in_arr)
        return out_arr

    def print_des(self, in_arr):
        print(f"\nSpectre: Selected design parameters:")
        in_arr_str = np.vectorize(str)(np.vectorize(Var)(in_arr))
        design_tbl = list()
        for row in self.des_df.itertuples():
            unit = '' if pd.isna(row.unit) else row.unit
            design_tbl.append([row.name, unit, *in_arr_str[:, row.Index].tolist()])
        print(tabulate(design_tbl, headers=['Param', 'Unit', *[f'#{i}' for i in range(in_arr.shape[0])]], tablefmt='simple_outline'))
        return

    # Measurement and reward
    def load_meas_csv(self, csv_file):
        # Read csv
        df = pd.read_csv(f"{csv_file}", dtype=str)

        # Assertions and fixing default values
        for row in df.itertuples():
            # Check name
            if pd.isna(row.name):
                raise ValueError(f"Spectre: Error! Undefined name exists!")
            
            # Check if err_fix_value exists
            if pd.isna(row.err_fix_value):
                raise ValueError(f"Spectre: Error! No 'err_fix_value' exists for parameter at index {row.Index}")
            
            # Check constraints and objectives
            if pd.isna(row.optimize):
                if not pd.isna(row.spec_value) or not pd.isna(row.obj_base_value):
                    raise ValueError(f"Spectre: Error! '{row.name}' is not for optimization, but has 'spec_value/obj_base_value'!")
            else:
                if row.optimize not in ['maximize', 'minimize']:
                    raise ValueError(f"Spectre: Error! Unknown optimization direction for '{row.name}'!")
                if pd.isna(row.spec_value) and pd.isna(row.obj_base_value):
                    raise ValueError(f"Spectre: Error! '{row.name}' optimization doesn't have 'spec_value/obj_base_value'!")

            # Check normalization methods
            if row.norm_method not in ["lin", "log"]:
                raise ValueError(f"Spectre: Error! Unknown 'norm_method' for '{row.name}'!")

        return df

    def _norm_meas_method(self, x, method, coef):
        if method == 'lin':
            return coef * x
        if method == 'log':
            return coef * math.log10(x)
        raise ValueError(f"Spectre: Error! Invalid 'norm_method': '{method}'!")

    def norm_meas(self, in_arr):
        try:
            self.meas_df
        except AttributeError:
            raise AttributeError(f"Spectre: Error! Attribute 'meas_df' doesn't exist. Use 'load_meas_csv' to initialize!")
        
        if len(in_arr.shape) != 2 or self.meas_size != in_arr.shape[1]:
            raise ValueError(f"Spectre: Error! Measurement dimension mismatch!")

        in_arr = in_arr.astype(float)
        num_sims = in_arr.shape[0]
        
        norm_method_arr = np.tile(self.meas_df['norm_method'].to_numpy().reshape(1,-1), (num_sims, 1))
        norm_coef_arr = np.tile(self.meas_df['norm_coef'].to_numpy().reshape(1,-1), (num_sims, 1)).astype(float)
        
        return np.vectorize(self._norm_meas_method)(in_arr, norm_method_arr, norm_coef_arr)

    def get_rew_from_norm_meas(self, in_t): 
        if isinstance(in_t, torch.Tensor):
            return self.reward_module(in_t)
        else:
            with torch.no_grad():
                return self.reward_module(torch.from_numpy(in_t).float()).cpu().numpy()

    def print_meas(self, in_arr):
        print(f"\nSpectre: Measurement Results:")

        in_arr = np.vectorize(Var)(in_arr)
        rewards = self.get_rew_from_norm_meas(self.norm_meas(in_arr))

        meas_tbl = []
        for row in self.meas_df.itertuples():
            name = row.name
            unit = '' if pd.isna(row.unit) else row.unit
            vals = in_arr[:, row.Index].tolist()
            
            # Objective display logic
            objective = ''
            if not pd.isna(row.obj_base_value):
                objective = 'max' if row.optimize == 'maximize' else 'min'
            
            # Spec meeting logic
            spec_val_raw = None if pd.isna(row.spec_value) else Var(row.spec_value)
            if spec_val_raw is None:
                spec_comp, spec_met = '', [''] * len(vals)
            else:
                if row.optimize == 'maximize':
                    spec_comp, spec_met = '>', ['Y' if x >= spec_val_raw else 'N' for x in vals]
                else: # minimize
                    spec_comp, spec_met = '<', ['Y' if x <= spec_val_raw else 'N' for x in vals]
            
            vals_str = np.vectorize(str)(vals).tolist()
            spec_val_str = '' if spec_val_raw is None else str(spec_val_raw)

            # Interleave values and Y/N markers
            spec_met_zip = [val for pair in zip(vals_str, spec_met) for val in pair]
            meas_tbl.append([name, unit, objective, spec_comp, spec_val_str, *spec_met_zip])
        
        # Summary row for rewards
        reward_mets = ['Y' if x >= 0 else 'N' for x in rewards]
        reward_vals = [f'{x:.2f}' for x in rewards]
        reward_zip = [val for pair in zip(reward_vals, reward_mets) for val in pair]
        
        meas_tbl.append(SEPARATING_LINE)
        meas_tbl.append(['Reward', '', '', '', '', *reward_zip])
        
        sim_headers = [f'#{i}' for i in range(len(vals))]
        header_zip = [val for pair in zip(sim_headers, [''] * len(vals)) for val in pair]
        
        print(tabulate(meas_tbl, headers=['Meas', 'Unit', 'Obj', '', 'Spec', *header_zip],
                       tablefmt='simple_outline', numalign='decimal', floatfmt='.2f'))
        print("")
        return

    def print_rew(self, in_arr):
        print("Spectre: Overall score:")
        rewards = self.get_rew_from_norm_meas(self.norm_meas(in_arr))
        reward_mets = ['Y' if x >= 0 else 'N' for x in rewards]
        reward_vals = [f'{x:.2f}' for x in rewards]
        
        print(tabulate([reward_vals, SEPARATING_LINE, reward_mets], 
                       headers=[f'#{i}' for i in range(in_arr.shape[0])],
                       tablefmt='simple_outline', numalign='decimal'))
        print("")
        return

    # Simulation flows
    def create_sim_dir(self, sim_dir):
        shutil.rmtree(sim_dir, ignore_errors=True)
        dir_path = Path(sim_dir)
        dir_path.mkdir(parents=True, exist_ok=True)
        return self.ckt_yaml['sim_dir']
        
    async def _write_single_des(self, id, des_vec):
        src_dir = Path(f"{self.ckt_yaml['src_dir']}/run_orig")
        dest_dir = Path(f"{self.ckt_yaml['sim_dir']}/simulation/run_{id:d}")
        if not dest_dir.exists():
            await aioshutil.copytree(src_dir, dest_dir)
            
        async with aiofiles.open(dest_dir / f"des.scs", 'w') as f:
            await f.write('// Design parameters\n')
            date_str = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
            await f.write(f'// Generated on: {date_str}\n')
            await f.write('// Author: Chun-Yen Yao\n\n')

            await f.write('parameters')
            for row in self.des_df.itertuples():
                name = row.name
                val = des_vec[row.Index]
                await f.write(f' \\\n    {name}={val}')
            await f.write('\n\n')
        return

    async def _write_batch_des(self, des_arr):
        num_sim = des_arr.shape[0]
        tasks = [self._write_single_des(i, des_arr[i, :]) for i in range(num_sim)]
        await asyncio.gather(*tasks)
        return num_sim

    def write_des(self, des_arr):
        print("Spectre: Overwrite design using current design parameters")
        return asyncio.run(self._write_batch_des(des_arr))

    async def _run_sim_file(self, id, work_dir, sim_file):
        proc = await asyncio.create_subprocess_exec(
            'bash', f"{sim_file}.sh",
            cwd=str(work_dir),
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await proc.communicate()
        if proc.returncode != 0:
            print(f"Spectre: Error! Simulation 'run_{id:d}/{sim_file}.sh' failed.")
        return proc.returncode

    async def _run_single_sim(self, id):
        work_dir = Path(self.ckt_yaml['sim_dir']) / f"simulation/run_{id:d}"
        await aioshutil.rmtree(work_dir / "result", ignore_errors=True)
        tasks = [self._run_sim_file(id, work_dir, f) for f in self.ckt_yaml['tests']]
        returncodes = await asyncio.gather(*tasks)
        return dict(zip(self.ckt_yaml['tests'], returncodes))

    async def _run_batch_sim(self, num_sim):
        tasks = [self._run_single_sim(i) for i in range(num_sim)]
        return await asyncio.gather(*tasks)

    def run_sim(self, num_sim):
        print("Spectre: Running simulations ...")
        t_cfg = self.ckt_yaml['max_time']
        max_seconds = 3600*t_cfg[0] + 60*t_cfg[1] + t_cfg[2]
        
        try:
            returncode_dicts = asyncio.run(Virtuoso.run_with_limit(max_seconds, self._run_batch_sim(num_sim)))[0]
            print("\nSpectre: Simulation Done!")
            return returncode_dicts
        except KeyboardInterrupt:
            print( "\nSpectre: Warning! User aborted explorations!")
            returncode_dicts = [0]*num_sim
            return returncode_dicts
        except asyncio.TimeoutError:
            print( "\nSpectre: Warning! Simulations too long! Force stop!")
            returncode_dicts = [0]*num_sim
            return returncode_dicts

    async def _load_single_meas(self, id, returncode_dict):
        work_dir = Path(self.ckt_yaml['sim_dir']) / f"simulation/run_{id:d}"
        name2id = {row.name: row.Index for row in self.meas_df.itertuples()}
        # Initializing with err_fix_value
        out_vec = [Var(row.err_fix_value) for row in self.meas_df.itertuples()]
        
        if returncode_dict == 0:
            return np.array(out_vec)
        for sim_file, ret_code in returncode_dict.items():
            if ret_code == 0:
                # The '.sh' ends with 'echo ... > result/<test>.done', so its exit
                # code is the echo's, i.e. whether 'result/' exists -- not whether
                # spectremdl wrote the measurements. A run that dies after creating
                # 'result/' still returns 0, so the file can be missing here.
                meas_file = Path(f"{work_dir}/result/{sim_file}.measure")
                if not meas_file.is_file():
                    print(f"Spectre: Warning! '{meas_file}' not found. Using 'err_fix_value' for '{sim_file}'.")
                    continue
                async with aiofiles.open(meas_file, 'r') as f:
                    lines = await f.readlines()
                    meas_found = False
                    for line in lines:
                        if "Top Measurements" in line:
                            meas_found = True
                        if meas_found and '=' in line:
                            parts = line.split()
                            if parts[0] in name2id:
                                try:
                                    out_vec[name2id[parts[0]]] = Var(parts[2])
                                except: pass
        return np.array(out_vec)

    async def _load_batch_meas(self, returncode_dicts):
        tasks = [self._load_single_meas(i, returncode_dicts[i]) for i in range(len(returncode_dicts))]
        out_arr = await asyncio.gather(*tasks)
        return np.array(out_arr)

    def load_meas(self, returncode_dicts):
        print("Spectre: Loading measurement results ...")
        return asyncio.run(self._load_batch_meas(returncode_dicts))

    async def _explore_single(self, id, des_vec):
        await self._write_single_des(id, des_vec)
        ret_dict = await self._run_single_sim(id)
        return await self._load_single_meas(id, ret_dict)

    async def _explore_batch(self, des_arr):
        tasks = [self._explore_single(i, des_arr[i, :]) for i in range(des_arr.shape[0])]
        meas_arr = await asyncio.gather(*tasks)
        return np.array(meas_arr)

    def explore(self, des_arr):
        print("Spectre: Running parallel exploration ...")
        t_cfg = self.ckt_yaml['max_time']
        max_seconds = 3600*t_cfg[0] + 60*t_cfg[1] + t_cfg[2]
        try:
            return asyncio.run(Virtuoso.run_with_limit(max_seconds, self._explore_batch(des_arr)))[0]
        except KeyboardInterrupt:
            print( "Spectre: Warning! User aborted explorations!")
            meas_arr = self.load_meas([0]*des_arr.shape[0])
            return meas_arr
        except asyncio.TimeoutError:
            print( "Spectre: Warning! Simulations too long! Force stop!")
            meas_arr = self.load_meas([0]*des_arr.shape[0])
            return meas_arr

    # Functions for agents
    def reset_init(self):
        self.init = False
        return

    def reset(self): # For multi-step RL
        if not self.init:
            self.init_des_arr = self.get_init_des()
            self.print_des(self.init_des_arr)
            self.init_norm_des_arr = self.norm_des(self.init_des_arr)
            self.init_meas_arr = self.explore(self.init_des_arr)
            self.print_meas(self.init_meas_arr)
            self.print_rew(self.init_meas_arr)
            self.init_norm_meas_arr = self.norm_meas(self.init_meas_arr)
            self.init = True
        else:
            self.print_des(self.init_des_arr)
            self.print_meas(self.init_meas_arr)
            self.print_rew(self.init_meas_arr)
        
        act  = self.init_norm_des_arr
        des  = self.init_des_arr
        meas = self.init_meas_arr
        obs  = self.init_norm_meas_arr
        rew  = self.get_rew_from_norm_meas(self.init_norm_meas_arr)
        info = dict(
            act  = act ,
            des  = des ,
            meas = meas,
            obs  = obs ,
            rew  = rew ,
        )
        return info

    def step(self, actions):
        norm_des_arr = actions
        if len(actions.shape) == 1:
            norm_des_arr = norm_des_arr.reshape(1, -1)
        
        des_arr = self.denorm_des(norm_des_arr)
        self.print_des(des_arr)
        meas_arr = self.explore(des_arr)
        self.print_meas(meas_arr)
        self.print_rew(meas_arr)
        norm_meas_arr = self.norm_meas(meas_arr)
        
        act  = self.norm_des(des_arr)
        des  = des_arr
        meas = meas_arr
        obs  = norm_meas_arr
        rew  = self.get_rew_from_norm_meas(norm_meas_arr)
        info = dict(
            act  = act ,
            des  = des ,
            meas = meas,
            obs  = obs ,
            rew  = rew ,
        )
        return info

    def replay(self, designs):
        des_arr = designs
        if len(designs.shape) == 1:
            des_arr = des_arr.reshape(1, -1)

        # Trigger discretization callbacks to fix the values
        num_des = des_arr.shape[0]
        # Updated to snake_case column names: pcell and pcell_param
        pcell_arr = np.tile(self.des_df['pcell'].to_numpy().reshape(1, -1), (num_des, 1))
        pcell_param_arr = np.tile(self.des_df['pcell_param'].to_numpy().reshape(1, -1), (num_des, 1))
        des_arr = np.vectorize(Var)(np.vectorize(self._pcell_cb)(des_arr, pcell_arr, pcell_param_arr))

        self.print_des(des_arr)
        meas_arr = self.explore(des_arr)
        self.print_meas(meas_arr)
        self.print_rew(meas_arr)

        norm_des_arr = self.norm_des(des_arr)
        norm_meas_arr = self.norm_meas(meas_arr)

        act  = norm_des_arr
        des  = des_arr
        meas = meas_arr
        obs  = norm_meas_arr
        rew  = self.get_rew_from_norm_meas(norm_meas_arr)
        info = dict(
            act  = act ,
            des  = des ,
            meas = meas,
            obs  = obs ,
            rew  = rew ,
        )
        return info


# Extension to support MA-Opt
class Reward_MAOpt(Reward):    
    def __init__(self, meas_df):
        super().__init__(meas_df)
        return

    def forward(self, performance):
        spec_penalty = torch.clamp(self.spec_coef * (performance - self.norm_spec), min=-1.0, max=0.0)
        obj_reward = torch.clamp(self.obj_base_coef * (performance - self.norm_obj_base), min=0.0)
        
        total_reward = torch.sum(obj_reward, dim=1)
        total_penalty = torch.sum(spec_penalty, dim=1)
        
        return total_reward + total_penalty


class Spectre_MAOpt(Spectre):
    def __init__(self, tech_yaml, ckt_yaml):
        super().__init__(tech_yaml, ckt_yaml)
        self.reward_maopt_module = Reward_MAOpt(self.meas_df)
        return

    # Extension functions to support MA-Opt
    def get_rew_from_norm_meas_maopt(self, in_t):
        if isinstance(in_t, torch.Tensor):
            return self.reward_maopt_module(in_t)
        else:
            with torch.no_grad():
                return self.reward_maopt_module(torch.from_numpy(in_t).float()).cpu().numpy()
    
    def print_meas_maopt(self, in_arr):
        print(f"\nSpectre: Measurement Results:")

        in_arr = np.vectorize(Var)(in_arr).astype(float)
        rewards = self.get_rew_from_norm_meas_maopt(in_arr)

        meas_tbl = []
        for row in self.meas_df.itertuples():
            name = row.name
            unit = '' if pd.isna(row.unit) else row.unit
            vals = in_arr[:, row.Index].tolist()
            
            # Objective display logic
            objective = ''
            if not pd.isna(row.obj_base_value):
                objective = 'max' if row.optimize == 'maximize' else 'min'
            
            # Spec meeting logic
            spec_val_raw = None if pd.isna(row.spec_value) else Var(row.spec_value)
            if spec_val_raw is None:
                spec_comp, spec_met = '', [''] * len(vals)
            else:
                if row.optimize == 'maximize':
                    spec_comp, spec_met = '>', ['Y' if x >= spec_val_raw else 'N' for x in vals]
                else: # minimize
                    spec_comp, spec_met = '<', ['Y' if x <= spec_val_raw else 'N' for x in vals]
            
            vals_str = np.vectorize(str)(vals).tolist()
            spec_val_str = '' if spec_val_raw is None else str(spec_val_raw)

            # Interleave values and Y/N markers
            spec_met_zip = [val for pair in zip(vals_str, spec_met) for val in pair]
            meas_tbl.append([name, unit, objective, spec_comp, spec_val_str, *spec_met_zip])
        
        # Summary row for rewards
        reward_mets = ['Y' if x >= 0 else 'N' for x in rewards]
        reward_vals = [f'{x:.2f}' for x in rewards]
        reward_zip = [val for pair in zip(reward_vals, reward_mets) for val in pair]
        
        meas_tbl.append(SEPARATING_LINE)
        meas_tbl.append(['Reward', '', '', '', '', *reward_zip])
        
        sim_headers = [f'#{i}' for i in range(len(vals))]
        header_zip = [val for pair in zip(sim_headers, [''] * len(vals)) for val in pair]
        
        print(tabulate(meas_tbl, headers=['Meas', 'Unit', 'Obj', '', 'Spec', *header_zip],
                       tablefmt='simple_outline', numalign='decimal', floatfmt='.2f'))
        print("")
        return

    def print_rew_maopt(self, in_arr):
        print("Spectre: Overall score (orignal MAOpt method):")
        rewards = self.get_rew_from_norm_meas_maopt(self.norm_meas(in_arr))
        reward_checks = self.get_rew_from_norm_meas(self.norm_meas(in_arr))
        reward_mets = ['Y' if x >= 0 else 'N' for x in reward_checks]
        reward_vals = [f'{x:.2f}' for x in rewards]
        
        print(tabulate([reward_vals, SEPARATING_LINE, reward_mets], 
                       headers=[f'#{i}' for i in range(in_arr.shape[0])],
                       tablefmt='simple_outline', numalign='decimal'))
        print("")
        return
    
    def reset_maopt(self): # For multi-step RL
        if not self.init:
            self.init_des_arr = self.get_init_des()
            self.print_des(self.init_des_arr)
            self.init_norm_des_arr = self.norm_des(self.init_des_arr)
            self.init_meas_arr = self.explore(self.init_des_arr)
            self.print_meas_maopt(self.init_meas_arr)
            self.print_rew_maopt(self.init_meas_arr)
            self.init_norm_meas_arr = self.norm_meas(self.init_meas_arr)
            self.init = True
        else:
            self.print_des(self.init_des_arr)
            self.print_meas_maopt(self.init_meas_arr)
            self.print_rew_maopt(self.init_meas_arr)
        
        act  = self.init_norm_des_arr
        des  = self.init_des_arr
        meas = self.init_meas_arr
        obs  = self.init_norm_meas_arr
        rew  = self.get_rew_from_norm_meas_maopt(self.init_norm_meas_arr)
        info = dict(
            act  = act ,
            des  = des ,
            meas = meas,
            obs  = obs ,
            rew  = rew ,
        )
        return info

    def step_maopt(self, actions): # Delta operation done in maopt.py
        norm_des_arr = actions
        if len(norm_des_arr.shape) == 1:
            norm_des_arr = norm_des_arr.reshape(1, -1)
        
        des_arr = self.denorm_des(norm_des_arr)
        self.print_des(des_arr)
        meas_arr = self.explore(des_arr)
        self.print_meas_maopt(meas_arr)
        self.print_rew_maopt(meas_arr)
        norm_meas_arr = self.norm_meas(meas_arr)
        
        act  = self.norm_des(des_arr)
        des  = des_arr
        meas = meas_arr
        obs  = norm_meas_arr
        rew  = self.get_rew_from_norm_meas_maopt(norm_meas_arr)
        info = dict(
            act  = act ,
            des  = des ,
            meas = meas,
            obs  = obs ,
            rew  = rew ,
        )
        return info

    def replay_maopt(self, designs):
        des_arr = designs
        if len(designs.shape) == 1:
            des_arr = des_arr.reshape(1, -1)

        # Trigger discretization callbacks to fix the values
        num_des = des_arr.shape[0]
        # Updated to snake_case column names: pcell and pcell_param
        pcell_arr = np.tile(self.des_df['pcell'].to_numpy().reshape(1, -1), (num_des, 1))
        pcell_param_arr = np.tile(self.des_df['pcell_param'].to_numpy().reshape(1, -1), (num_des, 1))
        des_arr = np.vectorize(Var)(np.vectorize(self._pcell_cb)(des_arr, pcell_arr, pcell_param_arr))

        self.print_des(des_arr)
        meas_arr = self.explore(des_arr)
        self.print_meas_maopt(meas_arr)
        self.print_rew_maopt(meas_arr)

        norm_des_arr = self.norm_des(des_arr)
        norm_meas_arr = self.norm_meas(meas_arr)

        act  = norm_des_arr
        des  = des_arr
        meas = meas_arr
        obs  = norm_meas_arr
        rew  = self.get_rew_maopt(norm_meas_arr)
        info = dict(
            act  = act ,
            des  = des ,
            meas = meas,
            obs  = obs ,
            rew  = rew ,
        )
        return info