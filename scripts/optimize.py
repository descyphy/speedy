# Main for analog optimizaer (AOPT)
import sys, time, argparse
from pathlib import Path
import importlib
from datetime import datetime, timedelta
import numpy as np
import torch
import yaml_ext
from environments.spectre import Spectre, Spectre_MAOpt
from buffers.history_buffer import HistoryBuffer

def main(
    tech_file,
    ckt_file,
    agent_file,
    save=True,
    history_file=None,
    runtime_file=None,
    critic_file=None,
    add_agent=False,
    add_seed=False,
    add_reward=False,
):
    date = datetime.today().strftime('%Y%m%d')[2:]

    tech_yaml = yaml_ext.file_load(tech_file)
    ckt_yaml = yaml_ext.file_load(ckt_file)
    agent_yaml = yaml_ext.file_load(agent_file)

    # Set up environment
    if agent_yaml['name'] == 'MAOpt':
        env = Spectre_MAOpt(tech_yaml, ckt_yaml)
    else:
        env = Spectre(tech_yaml, ckt_yaml)
    print(f"Optimize: Environment '{env.__class__.__name__}' initialized.")

    # Set up history buffer
    history_buffer = HistoryBuffer(env.des_size, env.meas_size)
    
    # Set seeds
    random_seed = agent_yaml['random_seed']
    if random_seed is None:
        random_seed = int(time.time() * 1000) % (2**32)
    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    # Set up agent
    agent_spec = importlib.util.spec_from_file_location('agent_module', Path(agent_yaml['src_file']))
    agent_module = importlib.util.module_from_spec(agent_spec)
    sys.modules['agent_module'] = agent_module
    agent_spec.loader.exec_module(agent_module)
    AgentClass = getattr(agent_module, agent_yaml['name'])

    # Set up agent
    agent = AgentClass(
        env,
        **agent_yaml['param']
    )
    print(f"Optimize: Agent '{agent_yaml['name']}' initialized.")

    # Main RL algorithm
    sim_time, pass_time, total_time, iter_time_dict = agent.train(history_buffer)

    try:
        actor_losses  = agent.actor_losses
        critic_losses = agent.critic_losses
    except:
        print("Optimize: No loss found")
        actor_losses = []
        critic_losses = []

    # Replay the best results
    epi_buf = history_buffer.epi_buf
    iter_buf = history_buffer.iter_buf
    sim_buf = history_buffer.sim_buf
    des_buf = history_buffer.des_buf
    meas_buf = history_buffer.meas_buf
    rew_buf = history_buffer.rew_buf

    best_reward = np.max(rew_buf)
    best_iter = iter_buf[np.argmax(rew_buf)]
    best_design = des_buf[np.argmax(rew_buf)]
    best_meas = meas_buf[np.argmax(rew_buf)]

    print("\nOptimize: Best design at iter {:d}".format(best_iter))
    env.replay(best_design)

    # Save actor, critic, replay buffer, and agent
    if save == True:
        print("Optimize: Save data ...")
        save_dir = ckt_yaml['sim_dir']
        dir_path = Path(save_dir)
        dir_path.mkdir(parents=True, exist_ok=True)

        
        for key, val in iter_time_dict.items():
            iter_time_dict[key] = str(timedelta(seconds=val))
        time_dict = dict(
            sim_time   = str(timedelta(seconds=sim_time  )),
            pass_time  = str(timedelta(seconds=pass_time )),
            total_time = str(timedelta(seconds=total_time)),
            iter_time  = iter_time_dict,
        )
        
        if history_file is None:
            history_file = f"{dir_path}/history-{date}-agent={agent.__class__.__name__}-seed={random_seed:d}-reward={best_reward:.4f}.npz"
        else:
            if add_agent:
                tokens = history_file.split('.')
                tokens[-2] = f"{tokens[-2]}-agent={agent.__clase__.__name__}"
                history_file = ".".join(tokens)
            if add_seed:
                tokens = history_file.split('.')
                tokens[-2] = f"{tokens[-2]}-seed={random_seed:d}"
                history_file = ".".join(tokens)
            if add_reward:
                tokens = history_file.split('.')
                tokens[-2] = f"{tokens[-2]}-reward={best_reward:.4f}"
                history_file = ".".join(tokens)
        if runtime_file is None:
            runtime_file = f"{dir_path}/runtime-{date}-agent={agent.__class__.__name__}-seed={random_seed:d}-reward={best_reward:.4f}.yaml"
        else:
            if add_agent:
                tokens = runtime_file.split('.')
                tokens[-2] = f"{tokens[-2]}-agent={agent.__clase__.__name__}"
                runtime_file = ".".join(tokens)
            if add_seed:
                tokens = runtime_file.split('.')
                tokens[-2] = f"{tokens[-2]}-seed={random_seed:d}"
                runtime_file = ".".join(tokens)
            if add_reward:
                tokens = runtime_file.split('.')
                tokens[-2] = f"{tokens[-2]}-reward={best_reward:.4f}"
                runtime_file = ".".join(tokens)
        if critic_file is None:
            critic_file = f"{dir_path}/critic-{date}-agent={agent.__class__.__name__}-seed={random_seed:d}-reward={best_reward:.4f}.pth"
        else:
            if add_agent:
                tokens = critic_file.split('.')
                tokens[-2] = f"{tokens[-2]}-agent={agent.__clase__.__name__}"
                critic_file = ".".join(tokens)
            if add_seed:
                tokens = critic_file.split('.')
                tokens[-2] = f"{tokens[-2]}-seed={random_seed:d}"
                critic_file = ".".join(tokens)
            if add_reward:
                tokens = critic_file.split('.')
                tokens[-2] = f"{tokens[-2]}-reward={best_reward:.4f}"
                critic_file = ".".join(tokens)
        
        history_buffer.save(history_file)
        print(f"Optimize: History buffer saved in {runtime_file}")
        yaml_ext.file_dump(time_dict, runtime_file)
        print(f"Optimize: Time information saved in {runtime_file}")
        try:
            agent.critic
            save_critic = True
        except:
            save_critic = False
        if save_critic:
            agent.save_critic(critic_file)
            print(f"Optimize: Critic saved in {critic_file}")
        print("Optimize: Save done!")
    print(" ")
    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Optimizer")

    # Positional argument (required)
    parser.add_argument("tech", help="Tech YAML file to be used", type=str)
    parser.add_argument("ckt", help="Ckt YAML file to be used", type=str)
    parser.add_argument("agent", help="Agent YAML file to be used", type=str)

    # Optional argument with a flag (short and long versions)
    # parser.add_argument("-o", "--outfile", help="Output logfile", default=None)
    parser.add_argument("--no-save", help="Use this if you don't want to save history", action='store_true')
    parser.add_argument("--history-file", help="Default is 'sim_dir/history-yymmdd-agent=name-seed=value-reward=value.npz'", type=str, default=None)
    parser.add_argument("--runtime-file", help="Default is 'sim_dir/runtime-yymmdd-agent=name-seed=value-reward=value.yaml'", type=str, default=None)
    parser.add_argument("--critic-file", help="Default is 'sim_dir/critic-yymmdd-agent=name-seed=value-reward=value.pth'", type=str, default=None)
    parser.add_argument("--add-agent", help="Use this if you want to add agent names when saving files", action='store_true')
    parser.add_argument("--add-seed", help="Use this if you want to add seed when saving files", action='store_true')
    parser.add_argument("--add-reward", help="Use this if you want to add reward score when saving files", action='store_true')

    #python scripts/optimize.py -h 
    # Accessing the values
    args = parser.parse_args()
    main(
        args.tech,
        args.ckt,
        args.agent,
        not args.no_save,
        args.history_file,
        args.runtime_file,
        args.critic_file,
        args.add_agent,
        args.add_seed,
        args.add_reward,
    )
