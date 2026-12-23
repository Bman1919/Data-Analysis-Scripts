Readable plots and bump analysis

Updated copy of the plotting code in the main folder, prepared in December 2026.

What changed

* Legends show each probe’s arm and height, such as “EO, 80 in”. Titles and axis labels use plain language.
* Probe names and heights are read from probes.csv, so setup details don’t need to be written in the code.
* New --bumps option: For each rise in outside air temperature, it creates a 24-hour close-up and a plot showing how much and how late each probe responds, by height and distance from the center. It also creates a single table, bumps_<dates>.csv.
* The height maps use colours based only on the tank probes, making the warm and cold layers easier to see.

Changed files: main.py, plotting.py, analysis.py, and analysis_helpers.py. All other files are unchanged from the main folder.

How to run

Place the Data folder with the Keyence CSV files and probes.csv next to main.py. Then run:

python main.py --plot_full --plot_by_arm --outside_comparison --plot_by_height_by_arm --three_by_two --bumps

You can add two optional columns to probes.csv: R, for distance from the center in the same units as Z, and arm_name, for a readable label for each arm.
