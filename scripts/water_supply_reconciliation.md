# Reconciliation note: area-retention metric vs water-supply dependence claim

**Reviewer Point H.** The abstract claims "~2 billion people" depend on
glacier-fed water (Immerzeel 2020), yet Fig. 9b shows that the basins
hosting most of those people — Indus, Ganges, Tarim, Amu Darya —
retain 87-98% of their glacier *area* under SSP5-8.5. The reviewer
argues this is internally inconsistent.

**Resolution.** The two metrics measure different things. The Immerzeel
et al. (2020) figure is a population-exposure count: 1.9 billion people
(0.3 B in basin + 1.6 B directly downstream) live in basins whose
upstream cryosphere modulates streamflow. Our Fig. 9b reports the
fraction of *glacier area* that physically survives to 2100. The
hydrologically critical transition for downstream water supply is the
**peak-water inflection** — the year at which seasonal meltwater
augmentation peaks and begins to decline — which precedes area
extinction by many decades.

The HMA basins specifically retain large glacier area to 2100 because
they are (i) high elevation (the Karakoram anomaly preserves
accumulation), (ii) cold-continental, and (iii) partly debris-covered.
But peak water in these basins falls between **2030 (Ganges,
Brahmaputra, monsoon-fed; Huss & Hock 2018, Rounce 2023)** and **2061
(Tarim; Rounce 2023)**, with Indus at 2053 and Amu Darya / Syr Darya
(Aral Sea basin) at 2047. After those years, dry-season meltwater
contribution declines even though the glaciers are still there.
Glacier-melt fractions of annual streamflow are 40.6% in the Upper
Indus (Lutz et al. 2014), 18-29% in the exorheic Ganges-Brahmaputra
(Kraaijenbrink et al. 2017), 25-53% in the endorheic Tarim/Amu Darya,
and <5% in the Mekong at its outlet (npj Clim. Atmos. Sci. 2025);
dry-season fractions are substantially higher than annual fractions in
each case.

The reviewer is therefore **partially right**: roughly 15-30% of the
2 B figure sits in basins where our area-retention metric is high
(>85%). Those people are not at risk of *glacier disappearance* by
2100; they are exposed to a **peak-water decline** that this paper's
area-CSD analysis does not directly diagnose. The mass-CSD analysis is
the appropriate companion metric here, and for Central Asia / HMA it
is significantly *negative* ($\tau = -0.28$, $p = 0.011$), which we
already discuss in the manuscript as a bimodal-regime signature
consistent with the peak-water transition.

**Recommended revised abstract phrasings** (in order of preference):

1. "...with implications for the timing of peak meltwater in
   glacier-fed basins serving over a billion people downstream
   (Immerzeel et al. 2020)."
2. "...with implications for the ~1.9 billion people living in or
   downstream of mountain water-tower basins, for whom the
   hydrologically critical transition is the peak-water inflection
   rather than glacier disappearance (Immerzeel et al. 2020; Huss &
   Hock 2018)."
3. "...with implications for water-supply timing in glacier-fed
   basins where ~1.9 billion people live (Immerzeel et al. 2020) —
   recognising that the dynamical mode of mass loss, not the
   asymptotic area, sets the year peak water passes."

The current "$\sim 2$ billion people whose dry-season water depends on
glacier-fed runoff" overclaims by conflating exposure with sole
dependence. Option 1 is the minimal defensible change; option 2 is
the most informative for a Nature-family reviewer; option 3 makes the
internal-consistency link to the rest of the manuscript explicit.

**Output files (absolute paths).**

- `/home/bijanf/Documents/climate_shift/glacier_outputs/paper/basin_water_reconciliation.csv`
- `/home/bijanf/Documents/climate_shift/glacier_outputs/paper/water_supply_reconciliation_summary.json`
- `/home/bijanf/Documents/climate_shift/scripts/water_supply_reconciliation.md`
