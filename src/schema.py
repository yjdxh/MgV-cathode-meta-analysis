"""Single source of truth for the database schema (used by the Excel template builder and the preprocessing code).
One ROW = one sample measured under one test condition (e.g. each current density of a rate test is its own row).
Rows from the same paper share ref_id -> GroupKFold by ref_id avoids leakage."""

# (column, group, dtype, unit, allowed values or '', description, required)
FIELDS = [
    # ---- provenance
    ("ref_id", "provenance", "str", "", "", "Paper ID, e.g. R001 (see sheet 'references')", True),
    ("doi", "provenance", "str", "", "", "DOI of the paper", True),
    ("year", "provenance", "int", "", "", "Publication year (used for the time-split validation)", True),
    ("sample_id", "provenance", "str", "", "", "Sample name used in the paper, e.g. 'MgVO-2'", True),
    ("is_control", "provenance", "cat", "", "Y|N", "Y if this is the paper's unmodified baseline sample", True),
    ("source_loc", "provenance", "str", "", "", "Where the value comes from, e.g. 'Fig.3b' / 'Table S2' / 'p5 text'", True),
    ("value_origin", "provenance", "cat", "", "text|table|figure_digitized|SI", "How the value was obtained", True),
    # ---- material / structure
    ("host_family", "material", "cat", "", "V2O5_ortho|V2O5_bilayer_xerogel|VO2_B|V3O7_H2V3O8|V6O13|NH4_vanadate|metal_vanadate|VOPO4|V_sulfide|other_V",
     "Host lattice family", True),
    ("formula", "material", "str", "", "", "Formula as reported, e.g. Mg0.3V2O5·1.1H2O", True),
    ("guest_species", "material", "cat", "", "none|H2O_only|H+|Li+|Na+|K+|NH4+|Mg2+|Ca2+|Mn2+|Zn2+|Al3+|Cu2+|Fe3+|organic_small|polymer|multiple",
     "Pre-intercalated (pillar) species other than water; 'H2O_only' if only structural water", True),
    ("guest_x_per_V", "material", "float", "mol per V", "", "Guest content normalised per V atom (e.g. Mg0.3V2O5 -> 0.15)", False),
    ("water_n_per_V", "material", "float", "mol per V", "", "Structural water per V (V2O5·1.2H2O -> 0.6). 0 if anhydrous", False),
    ("d_interlayer_nm", "material", "float", "nm", "", "Interlayer spacing from XRD (first low-angle layer peak, e.g. (001) of bilayer)", False),
    ("d_peak", "material", "str", "", "", "Which reflection d was taken from, e.g. (001)", False),
    ("ssa_m2g", "material", "float", "m2/g", "", "BET specific surface area", False),
    ("morphology", "material", "cat", "", "bulk_particle|nanoparticle|nanowire_belt_rod|nanosheet|nanoflower_3D|film|other", "Dominant morphology", False),
    ("carbon_composite", "material", "cat", "", "none|graphene_rGO|CNT|amorphous_C|polymer_conductive|other", "Conductive additive *inside* the active material", False),
    ("crystallinity", "material", "cat", "", "crystalline|low_crystalline|amorphous", "From XRD", False),
    ("v4_fraction", "material", "float", "0-1", "", "V4+/(V4++V5+) from XPS", False),
    ("oxygen_vacancy", "material", "cat", "", "Y|N|NA", "Paper claims oxygen vacancies", False),
    # ---- synthesis
    ("synth_method", "synthesis", "cat", "", "hydrothermal_solvothermal|sol_gel|solid_state|electrodeposition|chemical_ion_exchange|CVD_PVD|precipitation|electrochemical_activation|other",
     "Main synthesis route", True),
    ("synth_T_C", "synthesis", "float", "°C", "", "Highest temperature in the wet-chemistry step (hydrothermal T etc.)", False),
    ("anneal_T_C", "synthesis", "float", "°C", "", "Final annealing temperature; 0 if none", False),
    # ---- electrode & test
    ("electrolyte_class", "test", "cat", "", "APC_PhMgCl_AlCl3|MACC_MgCl2_AlCl3|Mg(TFSI)2_glyme|Mg(TFSI)2_MgCl2_glyme|Mg(ClO4)2_or_Mg(TFSI)2_AN_PC|Mg_borate_B(hfip)4|Mg(CB11H12)2|aqueous|other",
     "Electrolyte family", True),
    ("electrolyte_formula", "test", "str", "", "", "Full electrolyte as reported", True),
    ("contains_Cl", "test", "cat", "", "Y|N", "Electrolyte contains chloride (MgCl+ intercalation possible)", True),
    ("water_in_electrolyte", "test", "cat", "", "dry|wet_additive|aqueous", "Water status of electrolyte", True),
    ("anode", "test", "cat", "", "Mg_metal|activated_carbon|Mg_alloy|other", "Counter/anode in the cell", True),
    ("temperature_C", "test", "float", "°C", "", "Test temperature (25 if 'room temperature')", True),
    ("V_low", "test", "float", "V vs Mg/Mg2+", "", "Lower cut-off, converted to vs Mg/Mg2+", True),
    ("V_high", "test", "float", "V vs Mg/Mg2+", "", "Upper cut-off, converted to vs Mg/Mg2+", True),
    ("loading_mgcm2", "test", "float", "mg/cm2", "", "Active mass loading", False),
    ("active_wt_pct", "test", "float", "%", "", "Active material fraction in electrode", False),
    # ---- targets (record_type tells which ones are filled)
    ("record_type", "target", "cat", "", "rate|cycling", "rate = capacity at one current; cycling = long cycling result", True),
    ("current_mAg", "target", "float", "mA/g", "", "Current density for this record (convert C-rate with paper's 1C)", True),
    ("cycle_no", "target", "int", "", "", "For rate rows: cycle number at which capacity was read (e.g. 2 or 5)", False),
    ("capacity_mAhg", "target", "float", "mAh/g", "", "TARGET A: discharge capacity at current_mAg", False),
    ("avg_voltage_V", "target", "float", "V vs Mg/Mg2+", "", "TARGET C (optional): average discharge voltage", False),
    ("cycles_N", "target", "int", "", "", "For cycling rows: number of cycles", False),
    ("retention_pct", "target", "float", "%", "", "TARGET B: capacity retention after cycles_N (vs max or initial—note in notes)", False),
    ("notes", "provenance", "str", "", "", "Anything unusual", False),
]

# Shannon effective ionic radii (pm, CN=6 unless noted) for guest_species -> guest_radius_pm
GUEST_RADIUS_PM = {"none": 0, "H2O_only": 0, "H+": 0, "Li+": 76, "Na+": 102, "K+": 138, "NH4+": 148,
                   "Mg2+": 72, "Ca2+": 100, "Mn2+": 83, "Zn2+": 74, "Al3+": 53.5, "Cu2+": 73, "Fe3+": 64.5}
GUEST_CHARGE = {"none": 0, "H2O_only": 0, "H+": 1, "Li+": 1, "Na+": 1, "K+": 1, "NH4+": 1, "Mg2+": 2,
                "Ca2+": 2, "Mn2+": 2, "Zn2+": 2, "Al3+": 3, "Cu2+": 2, "Fe3+": 3}
