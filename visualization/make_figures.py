import argparse
import importlib

from visualization.common import apply_style
from visualization.tables import write_tables

# Figs. 1 and 3-8 and Tables 4-9 from the saved reads. Fig. 2 is a drawn diagram.
FIGURES = ("fig1_motivation", "fig3_thermal_visibility", "fig4_late_onset", "fig5_family_matrix", "fig6_robustness", "fig7_learning_rate",
           "fig8_m100")


def main():
    parser = argparse.ArgumentParser(description="figures and tables from the saved reads")
    parser.add_argument("--figures", default=",".join(FIGURES), help="comma list of figures")
    apply_style()
    for name in parser.parse_args().figures.split(","):
        importlib.import_module(f"visualization.{name}").make_figure()
    write_tables()


if __name__ == "__main__":
    main()
