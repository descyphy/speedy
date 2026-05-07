# Create des.csv and run_orig/des.scs
import argparse
from datetime import datetime
import pandas as pd

def main(proj, des_var, unit, def_val, pcell, pcell_param):
    unit = ["" if x == "_" else x for x in unit]
    pcell = ["" if x == "_" else x for x in pcell]
    pcell_param = ["" if x == "_" else x for x in pcell_param]
    
    with open(f"ckts/{proj}/run_orig/des.scs", 'w') as f:
        f.write(f"// ckts/{proj}/run_orig/des.scs generated on:\n")
        f.write(f"//     {datetime.now().strftime("%b %d %H:%M:%S %Y")}\n\n")
        f.write(f"parameters")
        for i in range(len(des_var)):
            f.write(f" \\\n    {des_var[i]}={def_val[i]}")
        f.write( "\n")

    data = {
        "name": des_var,
        "unit": unit,
        "min_value": "",
        "max_value": "",
        "min_search": "",
        "max_search": "",
        "init_value": def_val,
        "pcell": pcell,
        "pcell_param": pcell_param,
    }
    df = pd.DataFrame(data)
    df.to_csv(f"ckts/{proj}/des.csv", index=False)
    
    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Create des.scs and des.csv")

    # Positional argument (required)
    parser.add_argument("proj", help="Project name", type=str)
    parser.add_argument("--des-var", nargs="+", help="Design variables", type=str)
    parser.add_argument("--unit", nargs="+", help="Units", type=str)
    parser.add_argument("--def-val", nargs="+", help="Default values", type=str)
    parser.add_argument("--pcell", nargs="+", help="PCell", type=str)
    parser.add_argument("--pcell-param", nargs="+", help="PCell parameter", type=str)

    # Accessing the values
    args = parser.parse_args()
    assert len(args.des_var) == len(args.unit)
    assert len(args.des_var) == len(args.def_val)
    assert len(args.des_var) == len(args.pcell)
    assert len(args.des_var) == len(args.pcell_param)
    main(args.proj, args.des_var, args.unit, args.def_val, args.pcell, args.pcell_param)
    