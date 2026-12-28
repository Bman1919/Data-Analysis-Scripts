Readable plots and bump analysis

Updated copy of the plotting code in the main folder, prepared in December 2026.

What changed

* Legends show each probe’s arm and height, for example, “East Outer, 80 in”. Titles and axis labels are written in plain language.
* Probe names and heights are read from probes.csv, so there’s no need to enter those setup details in the code.
* The new --bumps option creates a 24-hour close-up for each rise in outside air temperature. It also plots how much each probe responds and how long the response takes, grouped by height and distance from the center. The results are collected in one table, `bumps_<dates>.csv`.
* The height maps use colors based only on readings from the tank probes, which makes the warm and cold layers easier to see.

Files changed: main.py, plotting.py, analysis.py, and analysis_helpers.py. All other files remain the same as in the main folder.

How to run

Place probes.csv next to main.py and create two folders for the Keyence CSV files:

* Data_week: 6–7 daily files for the overview plots and bump analysis.
* Data_zoom: 1–2 daily files covering the event you want to examine in close-up.

Each daily file covers 24 hours, from 11:09 one day to 11:09 the next, and is named for the day it ends. For example, dec_17_2026.csv covers Dec 16 at 11:09 through Dec 17 at 11:09.

Week (overview and bumps):

python main.py --database Data_week --plot_full --outside_comparison --plot_by_arm --plot_by_height_by_arm --three_by_two --bumps --lower_temp_bound -40

One or two days (close-up):

python main.py --database Data_zoom --plot_by_arm --plot_by_height_by_arm --three_by_two

The figures and bumps table are saved in the plots folder, and their filenames include the dates.

By default, the code excludes readings below −10 °C or above 20 °C. Adjust these limits with --lower_temp_bound and --upper_temp_bound. The week command sets --lower_temp_bound to -40 to include the coldest outside readings.

You can also add two optional columns to probes.csv: R for distance from the center, using the same units as Z, and arm_name for a readable label for each arm.
