# Hail and snowmelt in RUC

Set `ruc_hail_melt = true` in `[shared]` with `sf_surface_physics = 3`. The default is `false`. Keep the same value on restart. Enabled restarts require the saved `ruc_hail_pack` field. Earlier disabled checkpoints still use `false`. The packed ensemble route needs ordinary members for this option.

RUC counts separately reported hail with graupel. The precipitation total still counts each drop or pellet once. Only columns with incoming hail or some left in the pack use the hail calculation. Ordinary snow and graupel retain the WRF time-step factor even at short steps. For a tagged mixed pack where the limit applies, the rate is 5.6e-8 m/s/K before the land melt factor, with the original 1 K floor.

`ruc_hail_pack` tracks millimetres of water equivalent within SNOW. New separately reported hail adds to the tag. Melt removes tagged ice first and the tag cannot exceed remaining SWE. A start without this field treats inherited snow as unclassified. A scheme reporting only graupel cannot initiate the tag.

For patchy dense ice, exposed soil and ice exchange heat and vapour with the same air. The upper soil node sets the bare temperature. Melting ice is at 273.15 K. TSK, HFX and QFX are area means. T2 uses the mean skin and sensible flux. Longwave emission uses the area mean of the fourth powers at common emissivity. SNOWC reports the fraction used for exchange, cleared at melt-out and refreshed from the pack before the next solve.

On a partly covered cell, the exposed soil keeps its own moisture availability, evaporation resistance and vegetation. Only the ice fraction is saturated. Even when a trace of ice melts during the step, the next surface exchange uses the remaining physical cover.

Air, radiation, warm rain, skin storage and soil contact supply heat for fusion, limited by the mass available after vapour exchange. Water reaches infiltration and runoff. In a tagged column RUC uses the dense-ice solve at a fresh density of 450 kg/m3 or more. Without fresh fall it requires a bulk density of at least 350 kg/m3 or both air and skin at least 283 K. When contact heat suffices to melt a trace in one step, the bare skin pays the latent heat directly. Mixed or cold precipitation can stay below those thresholds. Existing light ice cannot be identified as hail from density alone.

The experimental heat and snow closure options keep their own solvers when selected. This option does not enable `ruc_snow_closure`. Use `false` for the original WRF transcription.
