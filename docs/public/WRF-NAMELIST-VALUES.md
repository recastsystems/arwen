# Which WRF namelist values import

Written by `python -m gpuwm.namelist_contract --page` from the tables
`gpuwm import-namelist` runs; `tests/test_namelist_values_page.py` fails when the
two differ. A key that is not here takes any value WRF allows, or a value the
importer checks against the other keys. Where only WRF's own default imports, the
line may stay or go: the run is the same. Pairings of schemes, the geometry of nests
and output intervals are checked by the importer itself: run
`gpuwm import-namelist` on the namelist to see them all at once.

`use_adaptive_time_step`, `use_theta_m` 0 and 1, and `max_dom` up to 21 import as
they are. A nest that moves imports too: `num_moves` and its rows become
`[[relocation.move]]` (or, when the rows move several nests, `moves = [...]` on
each nest's own `[[domain]]`), and `vortex_interval`, `track_level`, `max_vortex_speed`
and `corral_dist` become `[relocation.follow]`
([every key](../rw-wps-namelist-compatibility.md)). `--storm-nests` makes a
storm-following nest without a namelist ([storm nests](../storm-nests.md)).

## `&bdy_control`

| key | imports | why the rest is refused |
|---|---|---|
| `have_bcs_moist` | `.false.` | it belongs to a run after ndown.exe. |
| `have_bcs_scalar` | `.false.` | it belongs to a run after ndown.exe. |
| `multi_bdy_files` | `.false.` | the boundary values are kept in one place. |
| `open_xe` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `open_xs` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `open_ye` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `open_ys` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `periodic_x` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `periodic_y` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `polar` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `real_data_init_type` | `1` | the soil starts as real.exe starts it from metgrid.exe's files. |
| `symmetric_xe` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `symmetric_xs` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `symmetric_ye` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |
| `symmetric_ys` | `.false.` | the outer domain takes its boundaries from the forcing, a nest from its parent. |

## `&domains`

| key | imports | why the rest is refused |
|---|---|---|
| `aggregate_lu` | `.false.` | the dominant land use is taken class by class. |
| `cycle_x` | `.false.` | no WRF code reads it. |
| `cycle_y` | `.false.` | no WRF code reads it. |
| `extrap_type` | `2` | below the lowest source level wind and moisture are held constant. |
| `grid_allowed` | `.true.` | every domain up to max_dom runs. |
| `ideal_init_method` | `1` | it belongs to WRF's idealized cases. |
| `input_from_hires` | `.false.` | high-resolution child terrain input is rejected (children SINT + blend the parent terrain). |
| `interp_method_type` | `2` | only SINT (2, the WRF default per Registry.EM_COMMON:2301) is implemented. |
| `interp_theta` | `.false.` | temperature is interpolated, and potential temperature computed from it. |
| `irand` | `0` | no WRF code reads it. |
| `lats_to_mic` | `0` | it lays out wrf.exe's own processors and threads. |
| `linear_interp` | `1` | the initialization interpolates in height as interp_type and lagrange_order say. |
| `moad_grid_ratio` | `1` | no WRF code reads it. |
| `moad_time_step_ratio` | `1` | no WRF code reads it. |
| `nest_interp_coord` | `0` | isobaric nest re-interpolation is not implemented. |
| `num_ext_model_couple_dom` | `1` | no other model is coupled to the run. |
| `numtiles_inc` | `0` | it lays out wrf.exe's own processors and threads. |
| `numtiles_x` | `0` | it lays out wrf.exe's own processors and threads. |
| `numtiles_y` | `0` | it lays out wrf.exe's own processors and threads. |
| `qv_max_flag` | `1e-05` | the initialization limits water vapor with WRF's own numbers. |
| `qv_max_p_safe` | `10000.0` | the initialization limits water vapor with WRF's own numbers. |
| `qv_max_value` | `3e-06` | the initialization limits water vapor with WRF's own numbers. |
| `qv_min_flag` | `1e-06` | the initialization limits water vapor with WRF's own numbers. |
| `qv_min_p_safe` | `110000.0` | the initialization limits water vapor with WRF's own numbers. |
| `qv_min_value` | `1e-06` | the initialization limits water vapor with WRF's own numbers. |
| `reasonable_time_step_ratio` | `6.0` | it only says at which time step wrf.exe stops. |
| `reorder_mesh` | `.false.` | it lays out wrf.exe's own processors and threads. |
| `rh2qv_method` | `1` | relative humidity becomes vapor by WRF's first method. |
| `rh2qv_wrt_liquid` | `.true.` | relative humidity is read as humidity over liquid water. |
| `shw` | `2` | a nest takes its parent's values with WRF's own stencil. |
| `swap_x` | `.false.` | no WRF code reads it. |
| `swap_y` | `.false.` | no WRF code reads it. |
| `t_extrap_type` | `2` | below the lowest source level temperature follows 6.5 K per km. |
| `tile_strategy` | `0` | it lays out wrf.exe's own processors and threads. |
| `track_loc_in` | `0` | WRF's output along a flight track is not written. |
| `use_adaptive_time_step_dfi` | `.false.` | no WRF code reads it. |
| `use_levels_below_ground` | `.true.` | source levels below the ground are always part of the column. |
| `use_maxw_level` | `0` | the level of maximum wind is not added to the column. |
| `use_surface` | `.true.` | the analysed surface always joins the column the model levels are interpolated from. |
| `use_tavg_for_tsk` | `.false.` | the skin temperature comes from the analysis, not from a daily mean of the air. |
| `use_trop_level` | `0` | the tropopause level is not added to the column. |
| `vert_refine_fact` | `1` | it belongs to ndown.exe; gpuwm downscale does that work. |
| `vert_refine_method` | `0` | vertical nest refinement is rejected (identical e_vert/eta_levels/p_top on all domains). |
| `ztop` | `15000.0` | it belongs to WRF's idealized cases. |

## `&dynamics`

| key | imports | why the rest is refused |
|---|---|---|
| `actual_distance_average` | `.false.` | it belongs to the polar filter of WRF's global runs. |
| `base_lapse` | `50.0` | the initialization builds WRF's standard base state. |
| `base_lapse_strat` | `-11.0` | the initialization builds WRF's standard base state. |
| `base_pres` | `100000.0` | the initialization builds WRF's standard base state. |
| `base_pres_strat` | `0.0` | the initialization builds WRF's standard base state. |
| `coriolis2d` | `.false.` | no WRF code reads it. |
| `coupled_filtering` | `.true.` | it belongs to the polar filter of WRF's global runs. |
| `diff_opt` | `1`, `2` | 1 selects model-coordinate diffusion for km_opt=2/4; 2 selects the metric stress/scalar form. |
| `diff_opt_dfi` | `0` | it belongs to the digital filter's own pass. |
| `do_coriolis` | `.true.` | no WRF code reads it. |
| `do_curvature` | `.true.` | no WRF code reads it. |
| `do_gradp` | `.true.` | no WRF code reads it. |
| `dyn_opt` | `2` | WRF 4 has one core, the mass core. |
| `fft_filter_lat` | `91.0` | it belongs to the polar filter of WRF's global runs. |
| `gwd_opt` | `0`, `1`, `3` | must be 0, 1 or 3 on every domain (WRF v4.7.1: 1 the KIM drag, 3 the GSL drag suite; 2 is not ported). |
| `iso_temp` | `200.0` | the initialization builds WRF's standard base state. |
| `mix_full_fields` | `.false.`, `.true.` | must contain Fortran logicals; the coordinate operator and named source requests import supplied values as declared. Generic metric-operator import retains its established full-field resolution. |
| `moist_adv_opt` | `0`, `1`, `2`, `3`, `4` | transport of moisture: 0 ordinary, 1 positive definite, 2 monotonic, 3 WENO, 4 WENO with the positive-definite limiter (3 and 4 experimental). |
| `moist_mix2_off` | `.false.` | second-order mixing acts on water and scalars too. |
| `momentum_adv_opt` | `1`, `3` | 1 standard, 3 fifth-order WENO; the positive-definite WENO, 4, belongs to moist_adv_opt and scalar_adv_opt. |
| `non_hydrostatic` | `.true.` | non_hydrostatic=.false. requires WRF calc_p_rho_phi hydrostatic density and the small_step_prep hydrostatic geopotential solve; the engine currently advances nonhydrostatic vertical momentum instead. |
| `pert_coriolis` | `.false.` | it belongs to WRF's idealized cases. |
| `phi_adv_z` | `1` | geopotential is advected in the vertical in WRF's original form. |
| `pos_def` | `.false.` | it belongs to the polar filter of WRF's global runs. |
| `rad_nudge` | `0` | it belongs to WRF's idealized cases. |
| `rotated_pole` | `.false.` | no WRF code reads it. |
| `scalar_adv_opt` | `0`, `1`, `2`, `3`, `4` | transport of numbers, volumes and aerosol: 0 ordinary, 1 positive definite, 2 monotonic, 3 WENO, 4 WENO with the positive-definite limiter (3 and 4 experimental). |
| `scalar_mix2_off` | `.false.` | second-order mixing acts on water and scalars too. |
| `sfs_opt` | `0` | gpuwm implements sfs_opt = 0 only (nonlinear backscatter stresses are not implemented). |
| `swap_pole_with_next_j` | `.false.` | it belongs to the polar filter of WRF's global runs. |
| `tenddiag` | `0` | WRF's decoupled tendencies are not written. |
| `top_radiation` | `.false.` | no WRF code reads it. |
| `use_input_w` | `.false.` | the vertical wind of the input is not read. |
| `use_q_diabatic` | `0` | water is advected without the changes the microphysics makes in the step. |

## `&fdda`

| key | imports | why the rest is refused |
|---|---|---|
| `grid_fdda` | `0`, `1`, `2` | 0 disables nudging; 1 selects grid analysis nudging; 2 selects spectral nudging. Active modes require a positive analysis interval and complete prepared analyses. |
| `grid_sfdda` | `0`, `1`, `2` | Surface analysis nudging requires grid_fdda=1 and complete native auxinput9 OLD/NEW records. Mode 2 couples FASDAS to Noah. |
| `obs_nudge_opt` | `0`, `1` | 0 disables observation nudging; 1 reads native OBS_DOMAIN files and runs WRF observation weights and tendencies on the GPU. |

## `&geogrid`

| key | imports | why the rest is refused |
|---|---|---|
| `geog_data_res` | `30s`, `5m`, `albedo_modis`, `bnu_soil_30s`, `cglc_modis_lcz`, `default`, `gmted2010_30s`, `islscp_soiltemp`, `lowres`, `maxsnowalb_modis`, `modis_15s`, `modis_30s_lake`, `modis_fpar`, `modis_lai`, `soilgrids` | each '+'-separated token must be one gpuwm builds: 30s, 5m, albedo_modis, bnu_soil_30s, default, gmted2010_30s, islscp_soiltemp, lowres, maxsnowalb_modis, modis_15s, modis_30s_lake, modis_fpar, modis_lai, soilgrids from the GEOG tree, cglc_modis_lcz as the [static.highres] land cover (which also replaces terrain and soil); any other names a dataset gpuwm does not build. |
| `map_proj` | `lambert`, `mercator`, `polar` | implemented projections: 'lambert', 'mercator', 'polar'. |

## `&noah_mp`

| key | imports | why the rest is refused |
|---|---|---|
| `dveg` | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9` | WRF has no other value that ArWen runs |
| `noahmp_output` | `0`, `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_alb` | `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_btr` | `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_compact` | `2` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `opt_crop` | `0`, `1`, `2` | WRF has no other value that ArWen runs |
| `opt_crs` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_frz` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_gla` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_inf` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_infdv` | `0`, `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_irr` | `0`, `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_irrm` | `0`, `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_pedo` | `1` | gpuwm's Noah-MP port implements opt_pedo values [1] (native PEDOTRANSFER_SR2006 when opt_soil=3; inactive with table-category soils). |
| `opt_rad` | `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_rsf` | `1`, `2`, `3`, `4` | WRF has no other value that ArWen runs |
| `opt_run` | `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | WRF has no other value that ArWen runs |
| `opt_runsrf` | `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | WRF has no other value that ArWen runs |
| `opt_runsub` | `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8` | WRF has no other value that ArWen runs |
| `opt_scf` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_sfc` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_snf` | `1`, `2`, `3`, `4`, `5` | WRF has no other value that ArWen runs |
| `opt_snow_compact` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_soil` | `1`, `2`, `3`, `4` | WRF has no other value that ArWen runs |
| `opt_stc` | `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `opt_tbot` | `1`, `2` | WRF has no other value that ArWen runs |
| `opt_tdrn` | `0`, `1`, `2` | WRF has no other value that ArWen runs |
| `opt_tksno` | `1`, `2`, `3`, `4`, `5` | WRF has no other value that ArWen runs |
| `opt_wetland` | `0` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_aerosol_readtable` | `.true.` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_bandnumber_opt` | `1`, `2` | WRF has no other value that ArWen runs |
| `snicar_dust_optics_opt` | `0`, `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `snicar_dustoptics_opt` | `1` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_fresh_grain_opt` | `1`, `2` | WRF has no other value that ArWen runs |
| `snicar_ice_ri_opt` | `1`, `2`, `3` | WRF has no other value that ArWen runs |
| `snicar_lap_opt` | `0`, `1`, `2` | WRF has no other value that ArWen runs |
| `snicar_rtsolver_opt` | `2` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_snowbc_intmix` | `.true.`, `.false.` | WRF has no other value that ArWen runs |
| `snicar_snowdust_intmix` | `.true.`, `.false.` | WRF has no other value that ArWen runs |
| `snicar_snowoptics_opt` | `3` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_snowshape_opt` | `1`, `2`, `3`, `4` | WRF has no other value that ArWen runs |
| `snicar_solarspec_opt` | `0`, `1`, `2`, `3`, `4`, `5`, `6` | WRF has no other value that ArWen runs |
| `snicar_solver_opt` | `1`, `2` | WRF has no other value that ArWen runs |
| `snicar_use_aerosol` | `.true.` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |
| `snicar_use_oc` | `.false.` | Noah-MP v5 option (UCAR licence, not taken); ArWen runs the WRF-lineage v4.x Noah-MP, which has no such selector |

## `&physics`

| key | imports | why the rest is refused |
|---|---|---|
| `alb_sol` | `0`, `1` | must be 0 (unchanged land albedo) or 1 (sun-angle-dependent ALBSOL/ALBBCKSOL updated on radiation steps). |
| `bl_mynn_closure` | `2.5`, `2.6`, `3.0` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_cloudmix` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_cloudpdf` | `0`, `1`, `2` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_edmf` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_edmf_dd` | `0` | WRF 4.8.0 MYNN-EDMF 8f8e8b5 option; ArWen's MYNN generations do not read it |
| `bl_mynn_edmf_mom` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_edmf_tke` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_ess` | `1` | WRF 4.8.0 MYNN-EDMF 8f8e8b5 option; ArWen's MYNN generations do not read it |
| `bl_mynn_mixlength` | `0`, `1`, `2` | must be 1 or 2 (the implemented WRF MYNN mixing-length branches). |
| `bl_mynn_mixqt` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_mynn_mixscalars` | `0`, `1` | must be 0 (off) or 1 (MYNN scalar plume transport). |
| `bl_mynn_output` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `bl_pbl_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `7`, `8`, `9`, `10`, `11`, `12`, `16`, `17`, `99`, `900`, `901` | WRF has no other value that ArWen runs |
| `bl_pbl_physics = 6` | refused | WRF v4.6.1 to v4.8.0 define no bl_pbl_physics = 6 (the old MYNN level-3 selector), and wrf.exe stops on it ('The pbl option does not exist'); WRF selects the level-3 closure as bl_pbl_physics = 5 with bl_mynn_closure = 3.0, selecting the source-pinned WRF 4.7.1 MYNN generation |
| `bl_pbl_physics = 98` | refused | the WRF v4.7 surface-drag boundary-layer package (surfdragscheme) is not ported in this release |
| `chem_opt` | `0` | it belongs to WRF-Chem, which &chem switches. |
| `clean_atm_diag` | `0` | it belongs to WRF-Chem, which &chem switches. |
| `cu_physics` | `0`, `1`, `2`, `3`, `5`, `6`, `7`, `10`, `11`, `14`, `16`, `93`, `94`, `95`, `96`, `99` | WRF has no other value that ArWen runs |
| `cu_physics = 4` | refused | scale-aware SAS (WRF scalesasscheme) is not ported in this release; New SAS (96) is a different SAS generation |
| `cu_physics = 98` | refused | the WRF v4.7 cumulus package ducuscheme is not ported in this release |
| `default_soiltype` | `8` | land without a soil class becomes silty clay loam, WRF's class 8. |
| `dust_emis` | `0` | dust raised by the wind is not added to the aerosol. Checked only with `mp_physics` = 28, 29, 38. |
| `elec_physics` | `0` | WRF's lightning electrification is not implemented. |
| `erosion_dim` | `3` | it belongs to WRF-Chem, which &chem switches. |
| `flag_sm_adj` | `0`, `1` | real.exe's Noah-to-RUC soil moisture adjustment; must be 0 or 1, and nonzero requires RUC land surface. |
| `gsmdt` | `0.0` | Ferrier microphysics runs every time step. |
| `gwd_opt` | `0`, `1`, `3` | must be 0, 1 or 3 on every domain (WRF v4.7.1: 1 the KIM drag, 3 the GSL drag suite; 2 is not ported). |
| `icloud_bl` | `0`, `1` | WRF 4.7.1 MYNN control; nondefault values select wrf_471. Checked only with `bl_pbl_physics` = 5. |
| `ideal_xland` | `1` | it belongs to WRF's idealized cases. |
| `imomentum` | `0` | Grell 3D moves heat and water, not momentum. |
| `input_pft` | `.false.` | it belongs to the CLM land model, which is not implemented. |
| `insert_init_cloud` | `.false.` | a run starts with the clouds of its input only. |
| `isfflx` | `0`, `1` | must be 0 (surface heat/moisture fluxes off) or 1 (on); WRF value 2 also needs gpuwm's unported prescribed-flux/diffusion forcing path. |
| `isftcflx` | `0`, `1`, `2`, `3` | must be 0 (standard roughness over water), 1 (Donelan drag), 2 (Donelan drag with Garratt heat and moisture roughness) or 3 (Taylor-Yelland drag, MYNN surface layer only). |
| `iz0tlnd` | `0`, `1`, `2` | must be 0 (standard CZIL), 1 (Chen-Zhang), or 2 (fixed CZIL 0.1). |
| `kf_edrates` | `0`, `1` | 1 publishes KF entrainment/detrainment profiles and convective timescale; requires cu_physics=99. |
| `maxpatch` | `10` | it belongs to the CLM land model, which is not implemented. |
| `mfshconv` | `0`, `1` | must be 0 (off) or 1 (the EDMF shallow mass flux beside the QNSE PBL, module_bl_mfshconvpbl.F; WRF runs it only when the switch .EQ. 1, module_pbl_driver.F:1519). |
| `mosaic_lu` | `0`, `1` | must be 0 or 1; nonzero requires RUC land surface. |
| `mosaic_soil` | `0`, `1` | must be 0 or 1; nonzero requires RUC land surface. |
| `mp_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `6`, `7`, `8`, `9`, `10`, `11`, `13`, `14`, `15`, `16`, `17`, `18`, `19`, `21`, `22`, `24`, `26`, `27`, `28`, `29`, `30`, `38`, `40`, `50`, `51`, `52`, `53`, `55`, `56`, `95`, `96`, `97`, `106`, `900` | WRF has no other value that ArWen runs |
| `mp_physics = 12` | refused | mp_physics=12 (Milbrandt-Yau three-moment, package milbrandt3mom) is not ported, and WRF 4.6.1 and 4.7.1 do not build it either: their Registry.EM_COMMON has its package line commented out and they ship no module_mp_milbrandt3mom.F, so wrf.exe stops on it too. It predicts a third moment (reflectivity) for each precipitating class; the two-moment Milbrandt-Yau scheme (mp_physics=9) carries no third moment and is not run in its place. |
| `mp_physics = 32` | refused | mp_physics=32 (full Khain-Lynn spectral bin microphysics, package full_khain_lynn) is not ported. It carries mass and number in dozens of size bins per hydrometeor class; the fast spectral bin scheme (mp_physics=30) is a different, reduced scheme and is not run in its place. |
| `mp_physics = 98` | refused | mp_physics=98 (large-scale condensation, package lscondscheme) is not ported. It removes supersaturation as instantaneous rain with no cloud or ice species; no gpuwm scheme runs it, and none is run in its place. |
| `mp_physics = 99` | refused | mp_physics=99 (modified Kessler, package mkesslerscheme) is not ported. Its warm-rain rates differ from Kessler (mp_physics=1), which is not run in its place. |
| `mp_zero_out` | `0`, `1`, `2` | must be 0 (off), 1 (zero non-vapour species below mp_zero_out_thresh) or 2 (also floor vapour at zero), WRF phys/module_microphysics_zero_out.F. |
| `mp_zero_out_all` | `0`, `1` | must be 0 (moist array only, the WRF v4.6.1 default) or 1 (also the scalar arrays). |
| `naer` | `1000000000.0` | cloud droplets forming on WRF-Chem's aerosol are not implemented. |
| `no_mp_heating` | `0`, `1` | must be 0 (microphysics latent heating on, the WRF default) or 1 (heating off, module_big_step_utilities_em.F:5770-5782). |
| `nssl_ccn_is_ccna` | `0` | the NSSL scheme counts its condensation nuclei in WRF's default way. |
| `nssl_disfrac` | `0.3` | WRF's lightning electrification is not implemented. |
| `nssl_ecrit` | `120000.0` | WRF's lightning electrification is not implemented. |
| `nssl_ibrkd` | `4` | WRF's lightning electrification is not implemented. |
| `nssl_idischarge` | `1` | WRF's lightning electrification is not implemented. |
| `nssl_ipelec` | `0` | WRF's lightning electrification is not implemented. |
| `nssl_isaund` | `12` | WRF's lightning electrification is not implemented. |
| `nssl_iscreen` | `0` | WRF's lightning electrification is not implemented. |
| `nssl_lightrad` | `12000.0` | WRF's lightning electrification is not implemented. |
| `nssl_ssat_output` | `0` | the NSSL scheme's supersaturation is not written. |
| `nudge_light_int` | `600` | nudging to observed lightning is not implemented. |
| `nudge_light_timee` | `7200` | nudging to observed lightning is not implemented. |
| `nudge_light_times` | `0` | nudging to observed lightning is not implemented. |
| `nudge_lightning` | `0` | nudging to observed lightning is not implemented. |
| `num_land_cat` | `20`, `21`, `61` | the MODIFIED_IGBP_MODIS_NOAH category count the static build stamps: 21, 20 where geog_data_res selects the 15 arc-second MODIS land use without its lake class (modis_15s), or 61 where geog_data_res names a Local Climate Zone land cover (cglc_modis_lcz) and the urban canopy runs with use_wudapt_lcz = 1 (the importer checks that pairing). |
| `num_months` | `12` | WRF's climatologies have 12 months. |
| `num_pft_clm` | `17` | it belongs to the CLM land model, which is not implemented. |
| `num_radn_layers` | `2` | Noah-MP v5 SNICAR band count; ArWen runs the WRF-lineage v4.x Noah-MP, which has no such control |
| `num_snow_layers` | `3` | no WRF code reads it. |
| `num_snso_layers` | `7` | no WRF code reads it. |
| `num_soil_cat` | `16` | the soil map has WRF's 16 categories. |
| `opt_thcnd` | `1`, `2` | must be 1 (Johansen soil thermal conductivity) or 2 (McCumber-Pielke). |
| `path_to_files` | `~/WRFV3/` | nudging to observed lightning is not implemented. |
| `pert_sas` | `.false.`, `.true.` | ARW omits the HWRF-only trigger perturbation, regardless of pert_sas (module_cu_sas.F:3063-3069, #if HWRF==1) |
| `progn` | `0` | cloud droplets forming on WRF-Chem's aerosol are not implemented. |
| `qna_update` | `0` | the aerosol is not updated from a wrfqnainp file during the run. Checked only with `mp_physics` = 28, 29, 38. |
| `ra_call_offset` | `-1`, `0` | must be -1 (old radiation call phase) or 0 (new radiation call phase). |
| `ra_lw_physics` | `0`, `1`, `3`, `4`, `5`, `7`, `31`, `99` | WRF has no other value that ArWen runs |
| `ra_lw_physics = 14` | refused | WRF RRTMG-K longwave is not ported; RRTMG (4, with ra_rrtmg_variant = rrtmg_legacy for WRF's transcription) is the nearest scheme and is a different k-distribution |
| `ra_lw_physics = 24` | refused | WRF fast RRTMG longwave (module_ra_rrtmg_lwf) is a separately coded solver that is not ported; ra_lw_physics = 4 with ra_rrtmg_variant = rrtmg_legacy runs WRF's RRTMG transcription |
| `ra_sw_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `7`, `99` | WRF has no other value that ArWen runs |
| `ra_sw_physics = 14` | refused | WRF RRTMG-K shortwave is not ported; RRTMG (4, with ra_rrtmg_variant = rrtmg_legacy for WRF's transcription) is the nearest scheme and is a different k-distribution |
| `ra_sw_physics = 24` | refused | WRF fast RRTMG shortwave (module_ra_rrtmg_swf) is a separately coded solver that is not ported; ra_sw_physics = 4 with ra_rrtmg_variant = rrtmg_legacy runs WRF's RRTMG transcription |
| `scalar_pblmix` | `0`, `1` | must be 0 (off) or 1 (WRF post-PBL scalar diffusion). |
| `sf_lake_physics` | `0`, `1` | must be integer 0 (off) or 1 (CLM lake). |
| `sf_mynn_sfcflux_land` | `0`, `1`, `2`, `3`, `4` | must be 0 or 1 (Zilitinkevich 1995), 2 (Yang 2008), 3 (Garratt 1992) or 4 (GFS). |
| `sf_mynn_sfcflux_water` | `0`, `1`, `2`, `3`, `4`, `5` | must be 0 (COARE 3.0), 1 (COARE 3.5), 2 (Davis z0, COARE 3.5 zt), 3 (Davis z0, Garratt zt), 4 (Taylor-Yelland z0, COARE 3.5 zt) or 5 (GFS). |
| `sf_ocean_physics` | `0`, `1`, `2` | must be 0 (off), 1 (Pollard) or 2 (3DPWP) |
| `sf_sfclay_physics` | `0`, `1`, `2`, `3`, `4`, `5`, `7`, `10`, `89`, `91` | WRF has no other value that ArWen runs |
| `sf_surface_physics` | `0`, `1`, `2`, `3`, `4`, `7`, `8` | WRF has no other value that ArWen runs |
| `sf_surface_physics = 5` | refused | CLM4 (WRF clmscheme) is not ported in this release |
| `sf_surface_physics = 6` | refused | CTSM (WRF ctsmscheme) needs NCAR's external CTSM library, which this engine does not carry |
| `shalconv` | `0`, `1` | CU_SAS optional ARW shallow switch, default 1; explicit extension. |
| `shalwater_depth` | `-1.0` | WRF's shallow water roughness with one depth everywhere is not implemented. |
| `shalwater_z0` | `0`, `1` | must be 0 (off) or 1 (the shallow-water roughness blend). |
| `shcu_aerosols_opt` | `0` | it belongs to WRF-Chem, which &chem switches. |
| `shinhong_tke_diag` | `0` | these diagnostics are not written. |
| `slope_rad` | `0`, `1` | must be 0 or 1 on every domain (WRF Registry.EM_COMMON: 1 turns it on). |
| `sst_skin` | `0`, `1` | 0 disables skin SST; 1 evolves SSTSK and DTW |
| `swint_opt` | `0`, `1`, `2` | must be 0 (hold the radiation call's surface shortwave for the interval) or 1 (fit it to the zenith cosine at every radiation call and evaluate the fit on every step) or 2 (FARMS, gpuwm.core.farms). |
| `tempo_aerosolaware` | `0` | WRF 4.8.0 TEMPO flag; read only with mp_physics = 88 |
| `tempo_hailaware` | `0` | WRF 4.8.0 TEMPO flag; read only with mp_physics = 88 |
| `tice2tsk_if2cold` | `.false.` | the ice keeps the temperature the land scheme gives it. |
| `tke_budget` | `0`, `1` | MYNN TKE budget output |
| `topo_shading` | `0`, `1` | must be 0 or 1 on every domain (WRF Registry.EM_COMMON: 1 turns it on). |
| `topo_wind` | `0`, `1`, `2` | must be 0, 1 or 2 on every domain (WRF v4.7.1: 1 Jimenez-Dudhia, 2 the VAR form). |
| `tracercall` | `0` | no WRF code reads it. |
| `use_lakedepth` | `0`, `1` | must be integer 0 (constant depth) or 1 (input bathymetry). |
| `use_mp_re` | `0`, `1` | must be 0 (legacy-RRTMG calculated radii) or 1 (use the WRF microphysics scheme table). |
| `wif_fire_emit` | `.false.` | the smoke of burning vegetation is not added to the aerosol. Checked only with `mp_physics` = 28, 29, 38. |
| `wif_fire_inj` | `1` | it spreads the smoke of burning vegetation in height, and that smoke is not added to the aerosol. Checked only with `mp_physics` = 28, 29, 38. |
| `ysu_topdown_pblmix` | `0`, `1` | must be 0 or 1 (top-down radiation-driven PBL mixing). |

## `&share`

| key | imports | why the rest is refused |
|---|---|---|
| `wrf_core` | `ARW` | only ARW is supported. |

## `&time_control`

| key | imports | why the rest is refused |
|---|---|---|
| `adjust_input_times` | `.false.` | the times in the input files are taken as they are written. |
| `gmt` | `0.0` | wrf.exe and ArWen both take it from the start time. |
| `iau` | `0` | the import reads no analysis increments; gpuwm run --analysis does. |
| `iau_time_window_sec` | `3600.0` | it belongs to iau, which is off. |
| `input_from_hires` | `.false.` | a nest's terrain comes from its own static fields, not from USGS high-resolution files; gpuwm run --nest-ground gives a moving nest finer ground. |
| `julday` | `1` | wrf.exe and ArWen both take it from the start time. |
| `julyr` | `0` | wrf.exe and ArWen both take it from the start time. |
| `reset_simulation_start` | `.false.` | a run that continues another keeps that run's start. |
| `restart_begin` | `0` | restart files are written from the start of the run. |
| `restart_begin_d` | `0` | restart files are written from the start of the run. |
| `restart_begin_h` | `0` | restart files are written from the start of the run. |
| `restart_begin_m` | `0` | restart files are written from the start of the run. |
| `restart_begin_s` | `0` | restart files are written from the start of the run. |
| `restart_begin_y` | `0` | restart files are written from the start of the run. |
| `rsmas_data_path` | `.` | it names the files of input_from_hires, which are not read. |
| `self_test_domain` | `.false.` | WRF's self-test domain is not implemented. |
