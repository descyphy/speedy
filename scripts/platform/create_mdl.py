# Create des.csv and run_orig/des.scs
import argparse
from datetime import datetime

def main(proj, test, analysis, corner):
    suffix = "" if corner == "Nominal" else f"_{corner}"
    with open(f"ckts/{proj}/run_orig/{test}{suffix}.mdl", 'w') as f:
        f.write(f"// ckts/{proj}/run_orig/{test}{suffix}.mdl generated on:\n")
        f.write(f"//     {datetime.now().strftime("%b %d %H:%M:%S %Y")}\n//\n")
        f.write( "// For more details, please refer to the following Cadence manuals:\n")
        f.write( "//     SpectreMDL User Guide and Reference\n")
        f.write( "//     Advanced SpectreMDL Simulation\n\n\n")

        for anal in analysis:
            f.write(f"alias measurement {anal}run{{\n")
            f.write( "    // The following shows common expressions for measurements\n")
            f.write( "    // Use 'export' if you need this expression for meas.csv\n\n")
            
            # Inputs
            if anal == 'dc':
                f.write( "    // input real id_l = 0\n")
                f.write( "    // input real id_h = 0\n")
            # Analyses
            if anal == 'op':
                f.write( "    run dcOp\n")
            else:
                f.write(f"    run {anal}\n")
            # Outputs
            if anal == 'op':
                f.write("    // export real pwr = 1.8 * IPRB1:i\n")
                f.write("    // export real offset = abs(V(vdm_inn) - V(vdm_inp))\n")
            if anal == 'dc':
                f.write("    // real vodm_dc = V(vdm_out)\n")
                f.write("    // export real swing = (vodm_dc @ id_l) - (vodm_dc @ id_h)\n")
            if anal == 'ac':
                f.write("    // real adm_ac = db(vdm_out)\n")
                f.write("    // real acm_ac = db(vcm_out)\n")
                f.write("    // export real adm = adm_ac @ 1\n")
                f.write("    // export real acm = acm_ac @ 1\n")
                f.write("    // export real CMRR = adm - acm\n")
                f.write("    // export real UGF = cross(adm_ac, dir='fall, n=1, thresh=1)\n")
            if anal == 'stb':
                f.write("    // export real PM = stbrun:phaseMargin\n")
            if anal == 'noise':
                f.write("    // export real rmsNoise = rmsnoise( noiserun:in )\n")
            if anal == 'tran':
                f.write("    // export real power = -vdd * integ(trim(I(V0), from=0, to=2e-06)) / 2e-06\n")
                f.write("    // real err_high = trim(abs( (V(out) - 1 ) ), from=0, to=1e-6)\n")
                f.write("    // export real Tr = cross(err_high, n=-1, thresh=0.01)\n")
                f.write("    // real err_low = trim(abs( (V(out_load) ) ), from=1e-06, to=2e-06)\n")
                f.write("    // export real Tf = cross(err_low, n=-1, thresh=0.01) - 1e-06\n")
            f.write("}\n\n")

        # Main
        f.write("// Main simulation flow script\n")
        for anal in analysis:
            f.write(f"run {anal}run\n")
        for anal in analysis:
            if 'dc' in analysis:
                f.write("// The following is an example of how you can add inputs to the alias measurment block\n")
                f.write("// Make sure your simulation flow is correct to capture the exported outputs\n")
                f.write("// run dcrun(id_l = acrun -> id_l, id_h = acrun -> id_h)\n")

        f.write("\n")
        f.write("// The following shows how to let meas.csv recognize the values\n")
        f.write("// The term before = is what meas.csv will recognize\n")
        f.write("// Don't overlap this term with other mdl files\n")
        
        for anal in analysis:
            if anal == 'op':
                f.write(f"// export real pwr{suffix} = oprun -> pwr\n")
                f.write(f"// export real offset{suffix} = oprun -> offset\n")
            if anal == 'dc':
                f.write(f"// export real swing{suffix} = dcrun -> swing\n")
            if anal == 'ac':
                f.write(f"// export real adm{suffix} = acrun -> adm\n")
                f.write(f"// export real acm{suffix} = acrun -> acm\n")
                f.write(f"// export real CMRR{suffix} = acrun -> CMRR\n")
                f.write(f"// export real UGF{suffix} = acrun -> UGF\n")
            if anal == 'stb':
                f.write(f"// export real PM{suffix} = stbrun -> PM\n")
            if anal == 'noise':
                f.write(f"// export real rmsNoise{suffix} = noiserun -> rmsnoise\n")
            if anal == 'tran':
                f.write(f"// export real power{suffix} = tranrun -> power\n")
                f.write(f"// export real Tr{suffix} = tranrun -> Tr\n")
                f.write(f"// export real Tf{suffix} = tranrun -> Tf\n")

        f.write("\n// Make sure your last line is always empty\n")
    
    return

if __name__ == "__main__":
    # Initialize parser
    parser = argparse.ArgumentParser(description="Create <tb>.mdl")

    # Positional argument (required)
    parser.add_argument("proj", help="Project name", type=str)
    parser.add_argument("test", help="Test name", type=str)
    parser.add_argument("--analysis", nargs="+", help="Analysis name", type=str)
    parser.add_argument("--corner", help="Corner name", default="Nominal", type=str)

    # Accessing the values
    args = parser.parse_args()
    main(args.proj, args.test, args.analysis, args.corner)
    