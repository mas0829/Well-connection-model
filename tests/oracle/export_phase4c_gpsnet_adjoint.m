% Export MATLAB golden oracle for Phase 4C:
%   1) Network graph modes (all_to_all, injectors_to_producers, user_defined_edges)
%   2) Egg GPSNet topology, 10-step forward simulation, and adjoint sensitivities
%   3) 3D compressible + pcOW + gravity model adjoint sensitivities (including
%      permx, state0 pressure/sw) and well control gradients (computeGradientAdjointAD)

run('D:\mrst\MRST-2026a\startup.m');
mrstModule add ad-core ad-blackoil ad-props deckformat incomp optimization network-models

oracleDir = fileparts(mfilename('fullpath'));
outPath = fullfile(oracleDir, 'phase4c_gpsnet_adjoint_oracle.mat');

%% Part 1 & 2: Egg deck -> GPSNet topology, forward, matchObservedOW & adjoint
eggDeckPath = 'D:\mrst\MRST-2026a\core\examples\data\Egg\MRST\Egg_Model_ECL.DATA';
deck = readEclipseDeck(eggDeckPath);
deck = convertDeckUnits(deck);

gravity on
[state0_egg, model_egg, schedule_egg] = initEclipseProblemAD(deck);

% Slice to first 10 steps for fast, deterministic oracle verification
sched10 = schedule_egg;
sched10.step.val = schedule_egg.step.val(1:10);
sched10.step.control = schedule_egg.step.control(1:10);
W_egg = sched10.control(1).W;

% Single perforation per well at bottom cell (matching eggGPSNetAdjoint.m)
Wnw = W_egg;
for i = 1:numel(Wnw)
    Wnw(i).cells = Wnw(i).cells(end);
end

% Network modes
nt_a2a = Network(Wnw(1:4), model_egg.G, 'type', 'all_to_all');
nt_i2p = Network(Wnw, model_egg.G, 'type', 'injectors_to_producers', ...
                 'injectors', 1:8, 'producers', 9:12);
edges_15 = [1 9; 2 9; 2 10; 3 9; 3 11; ...
            4 9; 4 10; 4 11; 4 12; ...
            5 10; 5 12; 6 11; 7 11; 7 12; 8 12];
nt_ude = Network(Wnw, model_egg.G, 'type', 'user_defined_edges', 'edges', edges_15);

net_a2a_edges = double(nt_a2a.network.Edges.EndNodes) - 1;
net_i2p_edges = double(nt_i2p.network.Edges.EndNodes) - 1;
net_ude_edges = double(nt_ude.network.Edges.EndNodes) - 1;

% Build GPSNet (gravity off, matching eggGPSNetAdjoint.m; supply explicit
% krPts scaling with w(1,4) so GPSNet.m line 121's pts.ow(1,4) typo is bypassed)
gravity off
pts = model_egg.fluid.krPts;
krScaling = {'SWL', pts.w(1,1), 'SWCR', pts.w(1,2), 'SWU', pts.w(1,3), ...
             'SOWCR', pts.ow(1,2), 'KRW', pts.w(1,4), 'KRO', pts.ow(1,4)};
gpsNet = GPSNet(model_egg, nt_ude, W_egg, 10, 'p0', 400*barsa, 'S0', [0.1, 0.9], ...
                'scaling', krScaling);
trainSetup = gpsNetSimulationSetup(gpsNet, sched10);

[cellEdgeNo, cellIx] = gpsNet.getMapping('cells');
[faceEdgeNo, faceIx] = gpsNet.getMapping('faces');

gps_L = nthroot(sum(model_egg.operators.pv ./ model_egg.rock.poro) * 25, 3);
gps_N = double(gpsNet.model.operators.N) - 1;
gps_T = double(gpsNet.model.operators.T);
gps_pv = double(gpsNet.model.operators.pv);
gps_cell_edge = double(cellEdgeNo(:)) - 1;
gps_cell_ix = double(cellIx(:)) - 1;
gps_face_edge = double(faceEdgeNo(:)) - 1;
gps_face_ix = double(faceIx(:)) - 1;
gps_W_cells = double(vertcat(gpsNet.W.cells)) - 1;
gps_W_WI = double(vertcat(trainSetup.schedule.control(1).W.WI));

% Synthetic perturbed reference simulation (10 steps)
refSetup = trainSetup;
refSetup.model.operators.pv = refSetup.model.operators.pv * 1.25;
refSetup.model.operators.T = refSetup.model.operators.T * 1.40;
for iw = 1:numel(refSetup.schedule.control(1).W)
    refSetup.schedule.control(1).W(iw).WI = refSetup.schedule.control(1).W(iw).WI * 1.20;
end
[refWS, refStates] = simulateScheduleAD(refSetup.state0, refSetup.model, refSetup.schedule);

% Base GPSNet forward simulation (10 steps)
[baseWS, baseStates] = simulateScheduleAD(trainSetup.state0, trainSetup.model, trainSetup.schedule);

nSteps = numel(baseStates);
nc_gps = gpsNet.model.G.cells.num;
nw_gps = numel(gpsNet.W);
fwd_p = zeros(nc_gps, nSteps);
fwd_sw = zeros(nc_gps, nSteps);
fwd_qWs = zeros(nw_gps, nSteps);
fwd_qOs = zeros(nw_gps, nSteps);
fwd_bhp = zeros(nw_gps, nSteps);
ref_qWs = zeros(nw_gps, nSteps);
ref_qOs = zeros(nw_gps, nSteps);
ref_bhp = zeros(nw_gps, nSteps);
for k = 1:nSteps
    fwd_p(:, k) = baseStates{k}.pressure;
    fwd_sw(:, k) = baseStates{k}.s(:, 1);
    fwd_qWs(:, k) = vertcat(baseWS{k}.qWs);
    fwd_qOs(:, k) = vertcat(baseWS{k}.qOs);
    fwd_bhp(:, k) = vertcat(baseWS{k}.bhp);
    ref_qWs(:, k) = vertcat(refWS{k}.qWs);
    ref_qOs(:, k) = vertcat(refWS{k}.qOs);
    ref_bhp(:, k) = vertcat(refWS{k}.bhp);
end

% Parameters for Egg GPSNet sensitivity check
config = {
    'porevolume',       1, 'linear', [], cellEdgeNo, cellIx, [0.01, 5]
    'conntrans',        1, 'log',    [], [],         [],     [0.001, 20]
    'transmissibility', 1, 'log',    [], faceEdgeNo, faceIx, [0.001, 100]};
prms = [];
for k = 1:size(config, 1)
    prms = addParameter(prms, trainSetup, ...
        'name', config{k, 1}, 'scaling', config{k, 3}, ...
        'boxLims', config{k, 4}, 'lumping', config{k, 5}, ...
        'subset', config{k, 6}, 'relativeLimits', config{k, 7});
end

weighting = {'WaterRateWeight', day/150, ...
             'OilRateWeight',   day/150, ...
             'BHPWeight',       1/(40*barsa)};
mismatchFn = @(model, states, schedule, states_ref, tt, tstep, state) ...
    matchObservedOW(model, states, schedule, states_ref, ...
                    'ComputePartials', tt, 'tStep', tstep, weighting{:}, ...
                    'state', state, 'from_states', false);

misfit_terms = mismatchFn(trainSetup.model, baseStates, trainSetup.schedule, refStates, false, [], []);
misfit_val = sum(vertcat(misfit_terms{:}));

objh = @(tstep, model, state) mismatchFn(model, baseStates, trainSetup.schedule, refStates, true, tstep, state);
sens_gps = computeSensitivitiesAdjointAD(trainSetup, baseStates, prms, objh);
grad_pv = double(sens_gps.porevolume(:));
grad_WI = double(sens_gps.conntrans(:));
grad_T = double(sens_gps.transmissibility(:));

pinit = gpsNet.getScaledParameterVector(trainSetup, prms, 'connscale', 1.0);
[eval_misfit, eval_scaled_grad] = evaluateMatch(pinit, mismatchFn, trainSetup, prms, refStates);
pinit = double(pinit(:));
eval_misfit = double(eval_misfit);
eval_scaled_grad = double(eval_scaled_grad(:));

%% Part 3: Small 3D compressible + pcOW + gravity adjoint sensitivities & controls
gravity on
G3 = computeGeometry(cartGrid([4, 3, 2], [40, 30, 20]));
kx = (80 + 5 * (1:G3.cells.num)') * milli * darcy;
ky = 0.8 * kx;
kz = 0.2 * kx;
rock3 = makeRock(G3, [kx, ky, kz], 0.25);

fluid3 = initSimpleADIFluid('phases', 'WO', ...
                            'mu', [1, 3]*centi*poise, ...
                            'rho', [1000, 800]*kilogram/meter^3, ...
                            'n', [2, 2], ...
                            'c', [1e-5, 2e-5]/barsa, ...
                            'pRef', 100*barsa, ...
                            'cR', 1e-5/barsa);
fluid3.pcOW = @(sW) 0.5*barsa*(1 - sW).^2;

W3_1 = verticalWell([], G3, rock3, 1, 1, 1:2, 'Type', 'rate', 'Val', 2.0/day, ...
                    'Comp_i', [1, 0], 'Name', 'I1', 'sign', 1);
W3_1 = verticalWell(W3_1, G3, rock3, 4, 3, 1:2, 'Type', 'bhp', 'Val', 90*barsa, ...
                    'Comp_i', [1, 0], 'Name', 'P1', 'sign', -1);

W3_2 = verticalWell([], G3, rock3, 1, 1, 1:2, 'Type', 'rate', 'Val', 3.0/day, ...
                    'Comp_i', [1, 0], 'Name', 'I1', 'sign', 1);
W3_2 = verticalWell(W3_2, G3, rock3, 4, 3, 1:2, 'Type', 'bhp', 'Val', 85*barsa, ...
                    'Comp_i', [1, 0], 'Name', 'P1', 'sign', -1);

sched3 = struct();
sched3.control(1).W = W3_1;
sched3.control(2).W = W3_2;
sched3.step = struct('val', repmat(10*day, 4, 1), 'control', [1; 1; 2; 2]);

state0_3 = initResSol(G3, 100*barsa, [0.2, 0.8]);
model3 = GenericBlackOilModel(G3, rock3, fluid3, 'gas', false);
setup3 = struct('state0', state0_3, 'model', model3, 'schedule', sched3);

% Perturbed reference for 3D problem
setup3_ref = setup3;
setup3_ref.model.operators.pv = setup3_ref.model.operators.pv * 1.2;
setup3_ref.model.operators.T = setup3_ref.model.operators.T * 1.3;
for c = 1:2
    for iw = 1:2
        setup3_ref.schedule.control(c).W(iw).WI = setup3_ref.schedule.control(c).W(iw).WI * 0.85;
    end
end
[ws3_ref, states3_ref] = simulateScheduleAD(setup3_ref.state0, setup3_ref.model, setup3_ref.schedule);
[ws3_base, states3_base] = simulateScheduleAD(setup3.state0, setup3.model, setup3.schedule);

m3_p = zeros(G3.cells.num, 4);
m3_sw = zeros(G3.cells.num, 4);
m3_qWs = zeros(2, 4);
m3_qOs = zeros(2, 4);
m3_bhp = zeros(2, 4);
m3_ref_qWs = zeros(2, 4);
m3_ref_qOs = zeros(2, 4);
m3_ref_bhp = zeros(2, 4);
for k = 1:4
    m3_p(:, k) = states3_base{k}.pressure;
    m3_sw(:, k) = states3_base{k}.s(:, 1);
    m3_qWs(:, k) = vertcat(ws3_base{k}.qWs);
    m3_qOs(:, k) = vertcat(ws3_base{k}.qOs);
    m3_bhp(:, k) = vertcat(ws3_base{k}.bhp);
    m3_ref_qWs(:, k) = vertcat(ws3_ref{k}.qWs);
    m3_ref_qOs(:, k) = vertcat(ws3_ref{k}.qOs);
    m3_ref_bhp(:, k) = vertcat(ws3_ref{k}.bhp);
end

w3 = {'WaterRateWeight', day/2, 'OilRateWeight', day/2, 'BHPWeight', 1/(10*barsa)};
objh3 = @(tstep, model, state) matchObservedOW(model, states3_base, setup3.schedule, states3_ref, ...
    'ComputePartials', true, 'tStep', tstep, w3{:}, 'state', state, 'from_states', false);

prms3 = [];
prms3 = addParameter(prms3, setup3, 'name', 'porevolume', 'scaling', 'linear', 'relativeLimits', [0.2, 5.0]);
prms3 = addParameter(prms3, setup3, 'name', 'transmissibility', 'scaling', 'log', 'relativeLimits', [0.2, 5.0]);
prms3 = addParameter(prms3, setup3, 'name', 'permx', 'type', 'multiplier', 'scaling', 'exp', 'relativeLimits', [0.2, 5.0]);
prms3 = addParameter(prms3, setup3, 'name', 'conntrans', 'scaling', 'log', 'relativeLimits', [0.2, 5.0]);
prms3 = addParameter(prms3, setup3, 'name', 'pressure', 'scaling', 'linear', 'relativeLimits', [0.5, 1.5]);
prms3 = addParameter(prms3, setup3, 'name', 'sw', 'scaling', 'linear');

sens3 = computeSensitivitiesAdjointAD(setup3, states3_base, prms3, objh3);
m3_grad_pv = double(sens3.porevolume(:));
m3_grad_T = double(sens3.transmissibility(:));
m3_grad_permx_mult = double(sens3.permx(:));
m3_grad_WI = double(sens3.conntrans(:));
m3_grad_p0 = double(sens3.pressure(:));
m3_grad_sw0 = double(sens3.sw(:));

objh3_ctrl = @(tstep, model, state) matchObservedOW(model, states3_base, setup3.schedule, states3_ref, ...
    'ComputePartials', true, 'tStep', tstep, w3{:});
ctrl_grads = computeGradientAdjointAD(setup3.state0, states3_base, setup3.model, setup3.schedule, objh3_ctrl);
m3_ctrl_grad_1 = double(ctrl_grads{1}(:));
m3_ctrl_grad_2 = double(ctrl_grads{2}(:));

m3_terms = matchObservedOW(setup3.model, states3_base, setup3.schedule, states3_ref, w3{:});
m3_misfit = sum(vertcat(m3_terms{:}));

save(outPath, '-v7', ...
    'net_a2a_edges', 'net_i2p_edges', 'net_ude_edges', ...
    'gps_L', 'gps_N', 'gps_T', 'gps_pv', 'gps_cell_edge', 'gps_cell_ix', ...
    'gps_face_edge', 'gps_face_ix', 'gps_W_cells', 'gps_W_WI', ...
    'fwd_p', 'fwd_sw', 'fwd_qWs', 'fwd_qOs', 'fwd_bhp', ...
    'ref_qWs', 'ref_qOs', 'ref_bhp', ...
    'misfit_val', 'grad_pv', 'grad_WI', 'grad_T', ...
    'pinit', 'eval_misfit', 'eval_scaled_grad', ...
    'm3_p', 'm3_sw', 'm3_qWs', 'm3_qOs', 'm3_bhp', ...
    'm3_ref_qWs', 'm3_ref_qOs', 'm3_ref_bhp', ...
    'm3_grad_pv', 'm3_grad_T', 'm3_grad_permx_mult', 'm3_grad_WI', ...
    'm3_grad_p0', 'm3_grad_sw0', 'm3_ctrl_grad_1', 'm3_ctrl_grad_2', 'm3_misfit');

fprintf('Exported Phase 4C oracle to %s\n', outPath);
fprintf('GPSNet misfit=%.6e, 3D misfit=%.6e\n', misfit_val, m3_misfit);
