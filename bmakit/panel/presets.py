"""
Presets that reproduce the hard-wired choices of the original SH-data code.
They are *not* applied unless you pass them explicitly.
"""

# Column rescaling hard-wired in the original ``_normalise_for_ml``.
SH_SCALE_FACTORS = {
    2: 1e6, 4: 100, 10: 100, 11: 1e3, 13: 100,
    15: 1e4, 18: 1e7, 31: 10, 32: 10, 33: 10, 34: 10,
}

# Variable labels for the Sala-i-Martin / Moral-Benito (SH.csv) layout:
# lag | X (cols 2-12 and 28-34) | Z (cols 13-27)
SH_VAR_NAMES_X = [
    "Initial GDP",
    "Population", "Pop. Growth", "Invest. Price", "Trade Openness",
    "Consump. Share", "Gov. Share", "Invest. Share", "Labor Force",
    "Life Expectancy", "Pop. Density", "Urban Pop.",
    "Malaria", "Pop. under 15", "Pop. over 65",
    "Primary Educ.", "Secondary Educ.", "Political Rights", "Civil Liberties",
]
# Time-invariant block, SH.csv columns 13-27.  Labels below were identified from the
# data (value ranges / country counts); columns 16, 17, 19, 21, 22, 23 are one each of
# {Tropical Area, Tropical Pop., Climate, Socialist, War Dummy, SW Openness} but the
# file has no header, so they are labelled by column number -- rename them if you know.
SH_VAR_NAMES_Z = [
    "Navigable Water",  # 13  (0-100 %)
    "Landlocked",       # 14  (dummy, 13 countries)
    "Air Distance",     # 15  (km)
    "Z16", "Z17",       # 16, 17  (fractions in [0, 1])
    "Land Area",        # 18  (km^2)
    "Z19",              # 19  (fraction in [0, 1])
    "Independence",     # 20  (0-2)
    "Z21", "Z22",       # 21, 22  (dummies, 7 and 10 countries)
    "Z23",              # 23  (index in [0, 1], 43 distinct values)
    "Europe",           # 24  (15 countries)
    "Sub-Sah. Africa",  # 25  (17 countries)
    "Latin America",    # 26  (20 countries)
    "East Asia",        # 27  (7 countries)
]
SH_VAR_NAMES_BAMLE = SH_VAR_NAMES_X + SH_VAR_NAMES_Z
