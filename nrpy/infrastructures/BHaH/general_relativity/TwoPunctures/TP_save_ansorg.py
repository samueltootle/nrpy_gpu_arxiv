"""
Register TwoPunctures code for saving Ansorg.psid files compatible with AMSS_NCKU.

This module generates C code for the save_ansorg_psid() function that outputs
spectral coefficients and black hole parameters in the format expected by
AMSS_NCKU's Ansorg initial data reader.

IMPORTANT: Coordinate transformation is required because:
- NRPy/TwoPunctures uses x-axis for puncture separation
- AMSS_NCKU uses y-axis for puncture separation

Coordinate transformation (NRPy x-axis → AMSS_NCKU y-axis):
- Position: x → y, y → -x (so bhy = ±par_b, bhx = 0)
- Momentum: bhpx = par_P[1], bhpy = -par_P[0], bhpz = par_P[2]
- Spin: bhsx = par_S[1], bhsy = -par_S[0], bhsz = par_S[2]

License: Lesser GNU Public License, version 2.0+

Authors: Based on TwoPunctures by Marcus Ansorg, Bernd Brügmann, Wolfgang Tichy
         AMSS_NCKU integration by Zachariah B. Etienne and collaborators
"""

import nrpy.c_function as cfc


def register_CFunction_save_ansorg_psid() -> None:
    """
    Register C function save_ansorg_psid().

    This function saves the TwoPunctures spectral solution to an Ansorg.psid file
    that is compatible with AMSS_NCKU's initial data reader.

    The output file format includes:
    - Header comments with Newton tolerance and target masses
    - Black hole parameters (mass, position, momentum, spin) for both punctures
    - Spectral grid dimensions
    - Spectral coefficients (one per line, %.16e precision)
    """
    includes = ["stdio.h", "time.h", "TP_utilities.h"]
    desc = """Save TwoPunctures spectral solution to AMSS_NCKU-compatible Ansorg.psid file.

Performs coordinate transformation from NRPy convention (x-axis separation)
to AMSS_NCKU convention (y-axis separation):
  Position: x -> y, y -> -x
  Momentum: Px -> Py, Py -> -Px, Pz -> Pz
  Spin:     Sx -> Sy, Sy -> -Sx, Sz -> Sz
"""
    cfunc_type = "void"
    name = "save_ansorg_psid"
    params = "const ID_persist_struct *restrict par, const char *filename"
    body = r"""  FILE *fp = fopen(filename, "w");
  if (!fp) {
    fprintf(stderr, "ERROR: Could not open %s for writing Ansorg.psid data\n", filename);
    return;
  }

  // Get current time for file header
  time_t now = time(NULL);
  char *time_str = ctime(&now);

  // Write header comments
  fprintf(fp, "#File created on %s", time_str);
  fprintf(fp, "#Newton_tol = %.16e\n", par->Newton_tol);
  fprintf(fp, "#Mp         = %.16e\n", par->target_M_plus);
  fprintf(fp, "#Mm         = %.16e\n", par->target_M_minus);

  // Coordinate transformation: NRPy x-axis -> AMSS_NCKU y-axis
  // Position: x -> y, y -> -x
  // For BH1 (plus): NRPy position is (+par_b, 0, 0) -> AMSS_NCKU (0, +par_b, 0)
  // For BH2 (minus): NRPy position is (-par_b, 0, 0) -> AMSS_NCKU (0, -par_b, 0)

  // BH1 (plus puncture) parameters
  fprintf(fp, "bhmass1      = %.16e\n", par->par_m_plus);
  fprintf(fp, "bhx1         = 0\n");
  fprintf(fp, "bhy1         = %.16e\n", par->par_b);
  fprintf(fp, "bhz1         = 0\n");
  // Momentum transformation: Px -> Py, Py -> -Px, Pz -> Pz
  fprintf(fp, "bhpx1        = %.16e\n", par->par_P_plus[1]);
  fprintf(fp, "bhpy1        = %.16e\n", -par->par_P_plus[0]);
  fprintf(fp, "bhpz1        = %.16e\n", par->par_P_plus[2]);
  // Spin transformation: Sx -> Sy, Sy -> -Sx, Sz -> Sz
  fprintf(fp, "bhsx1        = %.16e\n", par->par_S_plus[1]);
  fprintf(fp, "bhsy1        = %.16e\n", -par->par_S_plus[0]);
  fprintf(fp, "bhsz1        = %.16e\n", par->par_S_plus[2]);

  // BH2 (minus puncture) parameters
  fprintf(fp, "bhmass2      = %.16e\n", par->par_m_minus);
  fprintf(fp, "bhx2         = 0\n");
  fprintf(fp, "bhy2         = %.16e\n", -par->par_b);
  fprintf(fp, "bhz2         = 0\n");
  // Momentum transformation: Px -> Py, Py -> -Px, Pz -> Pz
  fprintf(fp, "bhpx2        = %.16e\n", par->par_P_minus[1]);
  fprintf(fp, "bhpy2        = %.16e\n", -par->par_P_minus[0]);
  fprintf(fp, "bhpz2        = %.16e\n", par->par_P_minus[2]);
  // Spin transformation: Sx -> Sy, Sy -> -Sx, Sz -> Sz
  fprintf(fp, "bhsx2        = %.16e\n", par->par_S_minus[1]);
  fprintf(fp, "bhsy2        = %.16e\n", -par->par_S_minus[0]);
  fprintf(fp, "bhsz2        = %.16e\n", par->par_S_minus[2]);

  // Write spectral grid dimensions
  const int n1 = par->npoints_A;
  const int n2 = par->npoints_B;
  const int n3 = par->npoints_phi;
  const int ntotal = n1 * n2 * n3;

  fprintf(fp, "data %d %d %d\n", n1, n2, n3);

  // Write spectral coefficients (coordinate-independent, no transformation needed)
  for (int i = 0; i < ntotal; i++) {
    fprintf(fp, "%.16e\n", par->v.d0[i]);
  }

  fclose(fp);
  fprintf(stderr, "Saved Ansorg.psid to %s (n1=%d, n2=%d, n3=%d, ntotal=%d)\n",
          filename, n1, n2, n3, ntotal);
"""
    cfc.register_CFunction(
        subdirectory="TwoPunctures",
        includes=includes,
        desc=desc,
        cfunc_type=cfunc_type,
        name=name,
        params=params,
        body=body,
    )
