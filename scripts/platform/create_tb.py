# Source scs to <tb>.scs and <tb>.sh
import argparse, re, os
from datetime import datetime

def get_dut_subckts(name, subckts):
    dut_subckts = list()
    if name in [x['name'] for x in subckts]:
        subckt = subckts[[x['name'] for x in subckts].index(name)]
        for child in subckt['children']:
            temp_subckts = get_dut_subckts(child, subckts)
            for temp_subckt in temp_subckts:
                if temp_subckt not in dut_subckts:
                    dut_subckts.append(temp_subckt)
        if name not in dut_subckts:
            dut_subckts.append(name)
    return dut_subckts

def main(proj, dut, tb, test, corner, des_var):
    sim_dir = os.environ['SPECTRE_SIM_DIR']
    
    with open(f"{sim_dir}/{tb}/{test}/{corner}/netlist/input.scs", 'r') as f:
        lines = f.readlines()

    subckt_pattern = re.compile(r"^subckt")
    end_pattern = re.compile(r"^ends")
    child_pattern = re.compile(r"^[ ]*[0-9a-zA-Z_]+[ ]+\([^\)]+\)[ ]+([0-9a-zA-Z_]+)")
    
    subckts = list()
    subckt_state = False
    line_num = 0
    while line_num < len(lines):
        if subckt_pattern.search(lines[line_num]):
            subckt = {'name': lines[line_num].split()[1], 'children': list()}
            subckt_state = True
            line_num += 1
            continue
        if end_pattern.search(lines[line_num]):
            subckts.append(subckt)
            subckt_state = False
            line_num += 1
            continue
        if subckt_state and child_pattern.search(lines[line_num]):
            new_child = child_pattern.search(lines[line_num]).group(1)
            if new_child not in subckt['children']:
                subckt['children'].append(new_child)
        line_num += 1
    dut_subckts = get_dut_subckts(dut, subckts)

    comment_pattern = re.compile(r"^//")
    param_pattern = re.compile(r"^parameters")
    inc_pattern = re.compile(r"^include")
    lib_pattern = re.compile(r"^// Library")
    subckt_pattern = re.compile(r"^subckt")
    end_pattern = re.compile(r"^// End of subcircuit")
    
    begin_state = True
    inc_state = False
    param_state = False
    lib_state = False
    subckt_state = False
    dut_subckt_state = False
    end_state = False
    out_lines = list()
    line_num = 0
    while line_num < len(lines):
        line = lines[line_num]

        if begin_state:
            if param_pattern.search(line):
                param_state = True
                begin_state = False
                temp_str = line.replace('parameters','')
                line_num += 1
                continue
            elif 'ade_e.scs' not in line:
                out_lines.append(line)

        if param_state:
            if '\\' in temp_str:
                temp_str = temp_str.replace('\\','').replace('\n','')
                temp_str += line
            else:
                tokens = temp_str.split()
                temp_str = "parameters"
                for token in tokens:
                    items = token.split('=')
                    if items[0] not in des_var:
                        if len(items) == 2:
                            temp_str += f" {items[0]}={items[1]}"
                        else:
                            temp_str += f" {items[0]}"
                out_lines.append(f"{temp_str}\n")
                param_state = False

        if inc_pattern.search(line) and 'ade_e.scs' not in line:
            inc_state = True
        elif inc_state and not inc_pattern.search(line):
            out_lines.append("include \"des.scs\"\n")
            out_lines.append("include \"dut.scs\"\n")
            out_lines.append("\n")
            inc_state = False
        if inc_state:
            out_lines.append(line)

        if lib_pattern.search(line):
            lib_state = True
            temp_str = line
            line_num += 1
            continue
        if lib_state:
            if comment_pattern.search(line):
                temp_str += line
            elif subckt_pattern.search(line):
                lib_state = False
                subckt_state = True
            else:
                lib_state = False
                end_state = True
                temp_str += line
                out_lines.append(temp_str)
                line_num += 1
                continue
        if subckt_state:
            temp_str += line
            if subckt_pattern.search(line):
                subckt = line.split()[1]
                dut_subckt_state = subckt in dut_subckts
            if end_pattern.search(line):
                if not dut_subckt_state:
                    out_lines.append(temp_str)
                    out_lines.append("\n")
                subckt_state = False

        if end_state:
            out_lines.append(line)
        
        line_num += 1

    suffix = "" if corner == "Nominal" else f"_{corner}"
    with open(f"ckts/{proj}/run_orig/{test}{suffix}.scs", 'w') as f:
        f.write(f"// ckts/{proj}/run_orig/{test}{suffix}.scs generated on:\n")
        f.write(f"//     {datetime.now().strftime("%b %d %H:%M:%S %Y")}\n//\n")
        f.write(''.join(out_lines))

    with open(f"ckts/{proj}/run_orig/{test}{suffix}.sh", 'w') as f:
        f.write( "#!/bin/bash\n#\n")
        f.write(f"# ckts/{proj}/run_orig/{test}{suffix}.sh generated on:\n")
        f.write(f"#     {datetime.now().strftime("%b %d %H:%M:%S %Y")}\n\n")
        
        f.write( "spectremdl -64 \\\n")
        f.write(f"    -batch {test}{suffix}.mdl \\\n")
        f.write(f"    -design {test}{suffix}.scs \\\n")
        f.write(f"    -measure {test}{suffix}.measure \\\n")
        f.write(f"    =log {test}{suffix}.log \\\n")
        f.write(f"    -outdir result \\\n" )
        f.write(f"    +aps +mt -format psfascii +lqtimeout 0 -env ade\n\n" )
        f.write(f"echo \"'{test}{suffix}' simulation DONE!\" > result/{test}{suffix}.done\n")

    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Convert the raw scs file to <tb>.scs and <tb>.sh")

    # Positional argument (required)
    parser.add_argument("proj", help="Project name", type=str)
    parser.add_argument("dut", help="DUT cell name", type=str)
    parser.add_argument("tb", help="TB cell name", type=str)
    parser.add_argument("test", help="Test name", type=str)
    parser.add_argument("--corner", help="Corner name", default="Nominal", type=str)
    parser.add_argument("--des-var", nargs="+", help="Design variables", type=str)

    # Accessing the values
    args = parser.parse_args()
    main(args.proj, args.dut, args.tb, args.test, args.corner, args.des_var)
    