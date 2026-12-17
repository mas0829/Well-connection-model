% export_phase4a_egg.m
% Golden reference outputs from MRST-2026a for Phase 4A:
%   1) Conforming corner-point GRDECL grid + computeGeometry + computeTrans
%   2) Faulted corner-point GRDECL grid + computeGeometry
%   3) Industrial Egg oil-water model (deck, grid, rock, fluid, EQUIL, schedule, 5 steps)
%   4) Tabulated PVDO + SWOF capillary pressure (pcOW) + well limit switching (rate -> bhp)
%
% Usage:
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_phase4a_egg.m')"

mrstModule add deckformat ad-core ad-props ad-blackoil

out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'phase4a_egg_oracle.mat');

% -------------------------------------------------------------------------
% 1. Conforming corner-point GRDECL grid (4x3x2, undulating pillars, ACTNUM)
% -------------------------------------------------------------------------
gravity reset off
cp_nx = 4; cp_ny = 3; cp_nz = 2;
cp_grdecl = simpleGrdecl([cp_nx, cp_ny, cp_nz], 0.08);
% Skew bottom pillars slightly to exercise slanted COORD interpolation
coords_m = reshape(cp_grdecl.COORD, 6, []);
coords_m(4, :) = coords_m(4, :) + 0.05;
coords_m(5, :) = coords_m(5, :) - 0.03;
cp_grdecl.COORD = coords_m(:);

act = ones(cp_nx * cp_ny * cp_nz, 1);
act([1, 7, 24]) = 0;
cp_grdecl.ACTNUM = int32(act);

G_cp = computeGeometry(processGRDECL(cp_grdecl, 'RepairZCORN', true));
rng(42);
cp_permx = (50 + 200 * rand(cp_nx * cp_ny * cp_nz, 1)) * milli * darcy;
cp_permy = 0.8 * cp_permx;
cp_permz = 0.2 * cp_permx;
cp_poro  = 0.15 + 0.1 * rand(cp_nx * cp_ny * cp_nz, 1);
rock_cp  = makeRock(G_cp, [cp_permx(G_cp.cells.indexMap), ...
                           cp_permy(G_cp.cells.indexMap), ...
                           cp_permz(G_cp.cells.indexMap)], ...
                    cp_poro(G_cp.cells.indexMap));
cp_T = computeTrans(G_cp, rock_cp);

cp_cartDims   = G_cp.cartDims;
cp_COORD      = cp_grdecl.COORD(:);
cp_ZCORN      = cp_grdecl.ZCORN(:);
cp_ACTNUM     = double(cp_grdecl.ACTNUM(:));
cp_nc         = G_cp.cells.num;
cp_nf         = G_cp.faces.num;
cp_nn         = G_cp.nodes.num;
cp_indexMap   = G_cp.cells.indexMap;
cp_volumes    = G_cp.cells.volumes;
cp_centroids  = G_cp.cells.centroids;
cp_face_areas = G_cp.faces.areas;

% -------------------------------------------------------------------------
% 2. Faulted corner-point GRDECL grid (4x2x3, vertical fault at i = 2 | 3)
% -------------------------------------------------------------------------
flt_nx = 4; flt_ny = 2; flt_nz = 3;
flt_grdecl = makeModel3([flt_nx, flt_ny, flt_nz], [40, 20, 15]);
% Drop i >= 3 cells down by 2.5 m across the fault plane at i=2/3
zc = reshape(flt_grdecl.ZCORN, 2*[flt_nx, flt_ny, flt_nz]);
zc(5:end, :, :) = zc(5:end, :, :) + 2.5;
flt_grdecl.ZCORN = zc(:);
flt_grdecl.ACTNUM = int32(ones(flt_nx * flt_ny * flt_nz, 1));

G_flt = computeGeometry(processGRDECL(flt_grdecl, 'RepairZCORN', true));
flt_cartDims  = G_flt.cartDims;
flt_COORD     = flt_grdecl.COORD(:);
flt_ZCORN     = flt_grdecl.ZCORN(:);
flt_ACTNUM    = double(flt_grdecl.ACTNUM(:));
flt_nc        = G_flt.cells.num;
flt_nf        = G_flt.faces.num;
flt_nn        = G_flt.nodes.num;
flt_volumes   = G_flt.cells.volumes;
flt_centroids = G_flt.cells.centroids;
flt_total_vol = sum(G_flt.cells.volumes);

% -------------------------------------------------------------------------
% 3. Industrial Egg oil-water model (base realization 0)
% -------------------------------------------------------------------------
egg_fn = 'D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA';
deck = convertDeckUnits(readEclipseDeck(egg_fn));
[state0, model, schedule] = initEclipseProblemAD(deck, ...
    'TimestepStrategy', 'none', 'UseLegacyModels', true);

G_egg = model.G;
rock_egg = model.rock;
fluid_egg = model.fluid;

egg_nc        = G_egg.cells.num;
egg_nf        = G_egg.faces.num;
egg_nn        = G_egg.nodes.num;
egg_cartDims  = G_egg.cartDims;
egg_indexMap  = G_egg.cells.indexMap;
egg_volumes   = G_egg.cells.volumes;
egg_centroids = G_egg.cells.centroids;
egg_perm      = rock_egg.perm;
egg_poro      = rock_egg.poro;
egg_ntg       = rock_egg.ntg;
egg_pv        = model.operators.pv;
egg_T         = model.operators.T;

% Fluid property + derivative probes
p_probe  = linspace(350*barsa, 450*barsa, 9)';
sw_probe = linspace(0.05, 0.95, 19)';
p_ad = initVariablesADI(p_probe);
bW_ad = fluid_egg.bW(p_ad);
bO_ad = fluid_egg.bO(p_ad);
muW_ad = fluid_egg.muW(p_ad);
muO_ad = fluid_egg.muO(p_ad);
pvM_ad = fluid_egg.pvMultR(p_ad);

bW_probe     = value(bW_ad);
muW_probe    = value(muW_ad);
bO_probe     = value(bO_ad);
muO_probe    = value(muO_ad);
pvMult_probe = value(pvM_ad);
rhoWS        = fluid_egg.rhoWS;
rhoOS        = fluid_egg.rhoOS;

sw_ad   = initVariablesADI(sw_probe);
krW_ad  = fluid_egg.krW(sw_ad);
krOW_ad = fluid_egg.krOW(1 - sw_ad);
krW_probe   = value(krW_ad);
krOW_probe  = value(krOW_ad);
dkrW_probe  = diag(krW_ad.jac{1});
dkrOW_probe = -diag(krOW_ad.jac{1});

egg_p0 = state0.pressure;
egg_s0 = state0.s;

W_egg = schedule.control(1).W;
nw_egg = numel(W_egg);
nperf_egg = numel(W_egg(1).cells);
egg_w_names    = {W_egg.name};
egg_w_cells    = zeros(nw_egg, nperf_egg);
egg_w_WI       = zeros(nw_egg, nperf_egg);
egg_w_dZ       = zeros(nw_egg, nperf_egg);
egg_w_refDepth = zeros(nw_egg, 1);
egg_w_val      = zeros(nw_egg, 1);
egg_w_sign     = zeros(nw_egg, 1);
egg_w_lims_bhp = zeros(nw_egg, 1);
for k = 1:nw_egg
    egg_w_cells(k, :)    = W_egg(k).cells(:)';
    egg_w_WI(k, :)       = W_egg(k).WI(:)';
    egg_w_dZ(k, :)       = W_egg(k).dZ(:)';
    egg_w_refDepth(k)    = W_egg(k).refDepth;
    egg_w_val(k)         = W_egg(k).val;
    egg_w_sign(k)        = W_egg(k).sign;
    egg_w_lims_bhp(k)    = W_egg(k).lims.bhp;
end
egg_dt_all = schedule.step.val;

% 5-step Egg oil-water simulation ([1, 4, 10, 15, 30] days = 60 days)
sched5 = schedule;
sched5.step.val = schedule.step.val(1:5);
sched5.step.control = schedule.step.control(1:5);
[ws5, st5] = simulateScheduleAD(state0, model, sched5);
egg_p5   = cell2mat(cellfun(@(s) s.pressure, st5(:)', 'UniformOutput', false));
egg_sw5  = cell2mat(cellfun(@(s) s.s(:, 1), st5(:)', 'UniformOutput', false));
egg_qWs5 = getWellOutput(ws5, 'qWs');
egg_qOs5 = getWellOutput(ws5, 'qOs');
egg_bhp5 = getWellOutput(ws5, 'bhp');

% -------------------------------------------------------------------------
% 4. Tabulated PVDO + SWOF pcOW + well limit switching (rate -> bhp)
% -------------------------------------------------------------------------
gravity reset on
G_lim = computeGeometry(cartGrid([5, 5, 2], [50, 50, 10]));
rock_lim = makeRock(G_lim, 50*milli*darcy, 0.2);

lim_swof = [0.10, 0.00, 0.90, 0.60*barsa;
            0.30, 0.08, 0.55, 0.35*barsa;
            0.50, 0.25, 0.25, 0.15*barsa;
            0.70, 0.55, 0.05, 0.05*barsa;
            0.90, 0.85, 0.00, 0.00*barsa];
lim_pvdo = [100*barsa, 1.05, 4.5*centi*poise;
            200*barsa, 1.02, 4.0*centi*poise;
            300*barsa, 1.00, 3.6*centi*poise];

sw_ext = [[lim_swof(1,1)-1; lim_swof(:,1); lim_swof(end,1)+1], lim_swof([1,1:end,end], 2:end)];
so_rev = 1 - sw_ext(end:-1:1, 1);
kro_rev = sw_ext(end:-1:1, 3);

f_lim = struct();
f_lim.rhoWS = 1000;
f_lim.rhoOS = 800;
f_lim.bW  = @(pw) 1 + 1e-5/barsa * (pw - 200*barsa);
f_lim.muW = @(pw) 0*pw + 1*centi*poise;
f_lim.bO  = @(po) interpTable(lim_pvdo(:, 1), 1./lim_pvdo(:, 2), po);
f_lim.muO = @(po) interpTable(lim_pvdo(:, 1), lim_pvdo(:, 3), po);
f_lim.krW = @(sw) interpTable(sw_ext(:, 1), sw_ext(:, 2), sw);
f_lim.krOW = @(so) interpTable(so_rev, kro_rev, so);
f_lim.pcOW = @(sw) interpTable(sw_ext(:, 1), sw_ext(:, 4), sw);

W_lim = verticalWell([], G_lim, rock_lim, 1, 1, 1:2, ...
    'Type', 'rate', 'Val', 120*meter^3/day, 'Radius', 0.1, ...
    'Comp_i', [1, 0], 'Name', 'INJ1', 'Sign', 1);
W_lim(1).lims = struct('rate', 120*meter^3/day, 'bhp', 215*barsa);

W_lim = verticalWell(W_lim, G_lim, rock_lim, 5, 5, 1:2, ...
    'Type', 'bhp', 'Val', 180*barsa, 'Radius', 0.1, ...
    'Comp_i', [0, 1], 'Name', 'PROD1', 'Sign', -1);
W_lim(2).lims = struct('bhp', 180*barsa, 'orat', -inf, 'lrat', -inf, 'wrat', -inf);

model_lim = TwoPhaseOilWaterModel(G_lim, rock_lim, f_lim);
st0_lim = initState(G_lim, W_lim, 200*barsa, [0.2, 0.8]);
sched_lim = simpleSchedule(repmat(5*day, 3, 1), 'W', W_lim);
[ws_lim, st_lim] = simulateScheduleAD(st0_lim, model_lim, sched_lim);

lim_p   = st_lim{end}.pressure;
lim_sw  = st_lim{end}.s(:, 1);
lim_qWs = [ws_lim{end}.qWs];
lim_qOs = [ws_lim{end}.qOs];
lim_bhp = [ws_lim{end}.bhp];
lim_switched_type = ws_lim{end}(1).type;

gravity reset off

save(out_file, ...
    'cp_cartDims', 'cp_COORD', 'cp_ZCORN', 'cp_ACTNUM', 'cp_permx', 'cp_permy', 'cp_permz', 'cp_poro', ...
    'cp_nc', 'cp_nf', 'cp_nn', 'cp_indexMap', 'cp_volumes', 'cp_centroids', 'cp_face_areas', 'cp_T', ...
    'flt_cartDims', 'flt_COORD', 'flt_ZCORN', 'flt_ACTNUM', 'flt_nc', 'flt_nf', 'flt_nn', ...
    'flt_volumes', 'flt_centroids', 'flt_total_vol', ...
    'egg_nc', 'egg_nf', 'egg_nn', 'egg_cartDims', 'egg_indexMap', 'egg_volumes', 'egg_centroids', ...
    'egg_perm', 'egg_poro', 'egg_ntg', 'egg_pv', 'egg_T', ...
    'p_probe', 'bW_probe', 'muW_probe', 'bO_probe', 'muO_probe', 'pvMult_probe', ...
    'sw_probe', 'krW_probe', 'krOW_probe', 'dkrW_probe', 'dkrOW_probe', 'rhoWS', 'rhoOS', ...
    'egg_p0', 'egg_s0', ...
    'egg_w_names', 'egg_w_cells', 'egg_w_WI', 'egg_w_dZ', 'egg_w_refDepth', 'egg_w_val', 'egg_w_sign', 'egg_w_lims_bhp', ...
    'egg_dt_all', 'egg_p5', 'egg_sw5', 'egg_qWs5', 'egg_qOs5', 'egg_bhp5', ...
    'lim_swof', 'lim_pvdo', 'lim_p', 'lim_sw', 'lim_qWs', 'lim_qOs', 'lim_bhp', 'lim_switched_type', ...
    '-v7');
fprintf('Exported Phase 4A oracle to %s\n', out_file);
