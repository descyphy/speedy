; Here are the procedures required for the platfrom

procedure( extGetDesVars( cv )
    let( ( q line desVars )
        
        unless( system( sprintf( nil "python scripts/platform/create_des_vars.py %s" cv~>cellName ) ) == 0
            error( "when running 'python scripts/platform/create_des_vars.py'!" )
        ) ; unless
        
        q = infile( "scripts/des_vars.log" )
        gets( line q )
        desVars = parseString( line )
        desVars = sort( desVars lambda( ( x y ) strcmp( x y ) < 0 ) )
        system( "rm -rf scripts/des_vars.log" )
        desVars
    ) ; let
) ; extGetDesVars

procedure( extGetDesVarInfo( cv desVar )
    prog( ( desRegex1 desRegex2 cdf unit defVal pcell pcellParam info ) 
        desRegex1 = pcreCompile( sprintf( nil "^(%s)$" desVar ) )
        desRegex2 = pcreCompile( sprintf( nil "[^0-9a-zA-Z](%s)[^0-9a-zA-Z]" desVar ) )
        
        foreach( inst cv~>instances
            if( member( inst~>libName pdkLibs ) then
                foreach( prop inst~>prop
                    when( type( prop~>value ) == 'string
                        when( pcreExecute( desRegex1 prop~>value ) || pcreExecute( desRegex2 prop~>value )
                            cdf = cdfGetInstCDF( inst )
                            unit = case( evalstring( sprintf( nil "cdf~>%s~>units" prop~>name ) )
                                ( "capacitance" "F" )
                                ( "current" "A" )
                                ( "lengthMetric" "m" )
                                ( "resistance" "Ohm" )
                                ( t "_" )
                            ) ; case
                            defVal = evalstring( sprintf( nil "cdf~>%s~>defValue" prop~>name ) )
                            pcell = inst~>cellName
                            pcellParam = case( prop~>name ; This is only for ext pcells
                                ( "w" "w" )
                                ( "l" "l" )
                                ( "multi" "multi" )
                                ( t "_" )
                            ) ; case
                            info = list( unit defVal pcell pcellParam )
                            return( info )
                        ) ; when                        
                    ); when
                ) ; foreach    
            else
                info = extGetDesVarInfo( dbOpenCellViewByType( inst~>libName inst~>cellName "schematic" "schematic" "r" ) desVar )
                when( info return( info ) )
            ) ; if
        ) ; foreach
        return( info )
    ) ; prog
) ; extGetDesVarInfo

procedure( extGetDutCellView( cv )
    prog( ( masterCv )
        foreach( inst cv~>instances
            when( inst~>name == "I0" ; we use I0 to identify DUT
                masterCv = dbOpenCellViewByType( inst~>libName inst~>cellName "schematic" "schematic" "r" )
                return( masterCv )
            ) ; when
        ) ; foreach
        return( nil )
    ) ; prog
) ; extGetDutCellView

procedure( extCreateProj( projName @key ( clean nil ) )
    when( clean extDeleteProj( projName ) )
    system( sprintf( nil "mkdir -p ckts/%s/run_orig" projName ) )
    printf( "Project 'ckts/%s' is created\n" projName )
    t
) ; extCreateProj

procedure( extDeleteProj( projName )
    system( sprintf( nil "rm -rf ckts/%s" projName ) )
    printf( "Project 'ckts/%s' is deleted\n" projName )
    t
) ; extDeleteProj

; Write run_orig/dut.scs
procedure( extCreateDut( projName @key ( cv geGetEditCellView() ) )
    let( ( tempLib tempCv master inst session p q line tempStr )
        ; Create wrapper
        tempLib = ddCreateLib( strcat( cv~>cellName "_wrapper" ) strcat( "./cadence/" cv~>cellName "_wrapper" ) )
        techSetTechLibName( tempLib cv~>libName )
        tempCv = dbOpenCellViewByType( strcat( cv~>cellName "_wrapper" ) strcat( cv~>cellName "_wrapper" ) "schematic" "schematic" "w" )
        master = dbOpenCellViewByType( cv~>libName cv~>cellName "symbol" "schematicSymbol" "r" )
        inst = dbCreateInst( tempCv master "I0" 0:0 "R0" )
        schCheck( tempCv )
        dbSave( tempCv )

        ; Write input.scs
        session = maeOpenSetup( strcat( cv~>cellName "_wrapper" ) tempCv~>cellName "maestro" )
        maeCreateTest(
            strcat( tempCv~>cellName "_test" )
            ?lib tempCv~>libName
            ?cell tempCv~>cellName
            ?view "schematic"
            ?simulator "spectre"
            ?session session
        ) ; maeCreateTest
        maeCreateNetlistForCorner(
            strcat( tempCv~>cellName "_test" ) "Nominal"
            sprintf( nil "%s/%s" getShellEnvVar( "SPECTRE_SIM_DIR" ) cv~>cellName )
            ?session session
        ) ; maeCreateNetlistForCorner
        maeCloseSession( ?session session )
        
        unless(
            system( sprintf( nil "python scripts/platform/create_dut.py %s %s" projName cv~>cellName ) ) == 0
            error( "when running 'python scripts/platform/create_dut.py'!" )
        ) ; unless

        ; Delete wrapper
        ddDeleteObj( ddGetObj( tempCv~>libName ) )
        dbClose( master )
        printf( "File 'ckts/%s/run_orig/dut.scs' is converted\n" projName )
        t
    ) ; let
) ; extCreateDut

; Write run_orig/des.scs and des.csv
procedure( extCreateDes( projName @key ( cv geGetEditCellView() ) )
    let( ( desVars p infos )
        desVars = extGetDesVars( cv )

        infos = mapcar( lambda( ( x ) extGetDesVarInfo( cv x ) ) desVars )
        infos = apply( 'mapcar 'list infos ) ; transpose
        unless(
            system(
                sprintf( nil "python scripts/platform/create_des.py %s --des-var %s --unit %s --def-val %s --pcell %s --pcell-param %s" 
                    projName
                    buildString( desVars " " )
                    buildString( car( infos ) " " )
                    buildString( cadr( infos ) " " )
                    buildString( caddr( infos ) " " )
                    buildString( cadddr( infos ) " " )
                ) ; sprintf
            ) == 0 ; system
            error( "when running 'python scripts/platform/create_des.py'!" )
        ) ; unless

        printf( "File 'ckts/%s/run_orig/des.scs' is converted\n" projName )
        printf( "File 'ckts/%s/des.csv' is converted\n" projName )
        t
    ) ; let run_orig/des.scs and des.csv
) ; extCreateDes

; Write multiple run_orig/<tb>.scs and run_orig/<tb>.sh
procedure( extCreateTb( projName @key ( axlSess axlGetWindowSession() ) )
    let( ( cellName testNames stdobj dut corners desVars )
        cellName = axlGetSessionCellName( axlSess )
        testNames = maeGetSetup( ?typeName "tests" ?session axlSess )
        stdobj = maeGetTestSession( car( testNames ) ?session axlSess )
        dut = extGetDutCellView( stdobj~>data~>designObj )

        foreach( testName testNames
            ; Check dut first
            stdobj = maeGetTestSession( testName ?session axlSess )
            unless( dut == extGetDutCellView( stdobj~>data~>designObj )
                error( "the DUT under testName: %s is different!" testName )
            )

            ; Find all corners
            corners = axlGetCornersForATest( axlSess testName )
            corners = mapcar( lambda( ( x ) if( car( x ) == "" "Nominal" car( x ) ) ) corners )
            foreach( corner corners
                ; Write raw input.scs
                maeCreateNetlistForCorner(
                    testName corner
                    sprintf( nil "%s/%s/%s/%s" getShellEnvVar( "SPECTRE_SIM_DIR" ) cellName testName corner )
                    ?session axlSess
                ) ; maeCreateNetlistForCorner

                desVars = extGetDesVars( dut )
                
                unless(
                    system(
                        sprintf( nil "python scripts/platform/create_tb.py %s %s %s %s --corner %s --des-var %s"
                            projName dut~>cellName cellName testName corner buildString( desVars " " )
                        ) ; sprintf
                    ) == 0 ; system
                    error( "when running 'python scripts/platform/create_tb.py'!" )
                ) ; unless
                
            ) ; foreach
        ) ; foreach

        foreach( testName testNames
            corners = axlGetCornersForATest( axlSess testName )
            corners = mapcar( lambda( ( x ) if( car( x ) == "" "Nominal" car( x ) ) ) corners )
            foreach( corner corners
                suffix = if( corner == "Nominal" "" sprintf( nil "_%s" corner ) )
                printf( "File 'ckts/%s/run_orig/%s%s.scs' is converted\n" projName testName suffix )
                printf( "File 'ckts/%s/run_orig/%s%s.sh' is converted\n" projName testName suffix )
            ) ; foreach
        ) ; foreach
        t
    ) ; let
) ; extCreateTb

; Write run_orig/<tb>.mdl (just a template)
procedure( extCreateMdl( projName @key ( axlSess axlGetWindowSession() ) )
    let( ( testNames stdobj dut corners analyses newAnalyses dcAnalyses )
        testNames = maeGetSetup( ?typeName "tests" ?session axlSess )
        stdobj = maeGetTestSession( car( testNames ) ?session axlSess )
        dut = extGetDutCellView( stdobj~>data~>designObj )
        
        foreach( testName testNames
            ; Check dut first
            stdobj = maeGetTestSession( testName ?session axlSess )
            unless( dut == extGetDutCellView( stdobj~>data~>designObj )
                error( "the DUT under testName: %s is different!" testName )
            ) ; unless

            analyses = maeGetEnabledAnalysis( testName ?session axlSess )
            newAnalyses = list()
            foreach( analysis analyses
                if( analysis == "dc" then
                    dcAnalyses = maeGetAnalysis( testName "dc" ?session axlSess )
                    foreach( dcAnalysis dcAnalyses
                        when( car( dcAnalysis ) == "saveOppoint" && cadr( dcAnalysis )
                            newAnalyses = cons( "op" newAnalyses )
                        ) ; when
                        when( car( dcAnalysis ) == "sweep" && cadr( dcAnalysis )
                            newAnalyses = cons( "dc" newAnalyses )
                        ) ; when
                    ) ; foreach
                else
                    newAnalyses = cons( analysis newAnalyses )
                ) ; if
            ) ; foreach
            newAnalyses = sort( newAnalyses lambda( ( x y ) strcmp( x y ) < 0 ) )

            ; Find all corners
            corners = axlGetCornersForATest( axlSess testName )
            corners = mapcar( lambda( ( x ) if( car( x ) == "" "Nominal" car( x ) ) ) corners )
            foreach( corner corners
                unless(
                    system(
                        sprintf( nil "python scripts/platform/create_mdl.py %s %s --analysis %s --corner %s"
                            projName testName buildString( newAnalyses " " ) corner
                        ) ; sprintf
                    ) == 0 ; system
                    error( "when running 'python scripts/platform/create_mdl.py'!" )
                ) ; unless
            ) ; foreach
        ) ; foreach
        
        foreach( testName testNames
            corners = axlGetCornersForATest( axlSess testName )
            corners = mapcar( lambda( ( x ) if( car( x ) == "" "Nominal" car( x ) ) ) corners )
            foreach( corner corners
                suffix = if( corner == "Nominal" "" sprintf( nil "_%s" corner ) )
                printf( "File 'ckts/%s/run_orig/%s%s.mdl' is converted\n" projName testName suffix )
            ) ; foreach
        ) ; foreach
        t
    ) ; let
) ; extCreateMdl

; Write ckt.yaml
procedure( extCreateYaml( projName @key ( axlSess axlGetWindowSession() ) )
    let( ( testNames stdobj dut corners )
        testNames = maeGetSetup( ?typeName "tests" ?session axlSess )
        stdobj = maeGetTestSession( car( testNames ) ?session axlSess )
        dut = extGetDutCellView( stdobj~>data~>cellView )
        
        foreach( testName testNames
            ; Check dut first
            stdobj = maeGetTestSession( testName ?session axlSess )
            unless( dut == extGetDutCellView( stdobj~>data~>cellView )
                error( "the DUT under testName: %s is different!" testName )
            ) ; unless
        ) ; foreach

        unless( system( sprintf( nil "python scripts/platform/create_yaml.py %s" projName ) ) == 0
            error( "when running 'python scripts/platform/create_yaml.py'!" )
        ) ; unless
        
        printf( "File 'ckts/%s/ckt.yaml' is converted\n" projName )
        t
    ) ; let
) ; extWriteCkt

; Write all
procedure( extCreateAll( projName @key
        ( clean nil )
        ( dut t )
        ( des t )
        ( tb  t )
        ( mdl t )
        ( yaml t )
    )
    let( ( axlSess testNames corners suffix stdobj cv )
        axlSess = axlGetWindowSession()
        testNames = maeGetSetup( ?typeName "tests" ?session axlSess )
        stdobj = maeGetTestSession( car( testNames ) ?session axlSess )
        cv = extGetDutCellView( stdobj~>data~>designObj )

        extCreateProj( projName ?clean clean )
        when( dut extCreateDut( projName ?cv cv ) )
        when( des extCreateDes( projName ?cv cv ) )
        when( tb extCreateTb( projName ?axlSess axlSess ) )
        when( mdl extCreateMdl( projName ?axlSess axlSess ) )
        when( yaml extCreateYaml( projName ?axlSess axlSess ) )

        printf( "\nSummary:\n" )
        printf( "Project 'ckts/%s' is created\n" projName )
        when( dut printf( "File 'ckts/%s/run_orig/dut.scs' is converted\n" projName ) )
        when( des printf( "File 'ckts/%s/run_orig/des.scs' is converted\n" projName ) )
        when( des printf( "File 'ckts/%s/des.csv' is converted\n" projName ) )
        foreach( testName testNames
            corners = axlGetCornersForATest( axlSess testName )
            corners = mapcar( lambda( ( x ) if( car( x ) == "" "Nominal" car( x ) ) ) corners )
            foreach( corner corners
                suffix = if( corner == "Nominal" "" sprintf( nil "_%s" corner ) )
                when( tb printf( "File 'ckts/%s/run_orig/%s%s.scs' is converted\n" projName testName suffix ) )
                when( tb printf( "File 'ckts/%s/run_orig/%s%s.sh' is converted\n" projName testName suffix ) )
                when( mdl printf( "File 'ckts/%s/run_orig/%s%s.mdl' is converted\n" projName testName suffix ) )
            ) ; foreach
        ) ; foreach
        when( yaml printf( "File 'ckts/%s/ckt.yaml' is converted\n" projName ) )
        t
    ) ; let
) ; extCreateAll
