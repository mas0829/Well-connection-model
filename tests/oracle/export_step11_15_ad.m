% export_step11_15_ad.m
% Golden reference outputs from MRST-2026a for Phase 3 (AD-OO TwoPhaseOilWaterModel).
%
% Usage:
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_step11_15_ad.m')"

mrstModule add ad-core ad-props ad-blackoil

out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'step11_15_oracle.mat');

gravity reset off
G = computeGeometry(cartGrid([10, 10, 1], [100, 100, 10]));
rock = makeRock(G, 100*milli*darcy, 0.2);

fluid = initSimpleADIFluid('phases', 'WO', ...
                           'mu', [1, 5]*centi*poise, ...
                           'rho', [1000, 800]*kilogram/meter^3, ...
                           'n', [2, 2], ...
                           'c', [1e-5, 2e-5]/barsa, ...
                           'cR', 1e-6/barsa, ...
                           'pRef', 100*barsa);

W = verticalWell([], G, rock, 1, 1, 1, ...
                 'Type', 'rate', 'Val', 20*meter^3/day, ...
                 'Radius', 0.1, 'Comp_i', [1, 0], 'Name', 'I1');
W = verticalWell(W, G, rock, 10, 10, 1, ...
                 'Type', 'bhp', 'Val', 100*barsa, ...
                 'Radius', 0.1, 'Comp_i', [0, 1], 'Name', 'P1');

state0 = initState(G, W, 150*barsa, [0.2, 0.8]);
model = TwoPhaseOilWaterModel(G, rock, fluid);
schedule = simpleSchedule(repmat(10*day, 5, 1), 'W', W);

[ws, states] = simulateScheduleAD(state0, model, schedule);

T_op = model.operators.T;
p_step1 = states{1}.pressure;
s_step1 = states{1}.s;
p_step5 = states{5}.pressure;
s_step5 = states{5}.s;
qWs_step5 = [ws{5}.qWs];
qOs_step5 = [ws{5}.qOs];
bhp_step5 = [ws{5}.bhp];

% 1D gravity hydrostatic equilibrium (compressible single/two-phase)
gravity reset on
Gv = computeGeometry(cartGrid([1, 1, 10], [10, 10, 100]));
rv = makeRock(Gv, 100*milli*darcy, 0.2);
fv = initSimpleADIFluid('phases', 'WO', ...
                        'mu', [1, 5]*centi*poise, ...
                        'rho', [1000, 800]*kilogram/meter^3, ...
                        'n', [2, 2], ...
                        'c', [1e-4, 2e-4]/barsa, ...
                        'pRef', 100*barsa);
bcv = pside([], Gv, 'Top', 100*barsa, 'sat', [1, 0]);
st0_v = initState(Gv, [], 100*barsa, [1.0, 0.0]);
model_v = TwoPhaseOilWaterModel(Gv, rv, fv);
sched_v = simpleSchedule(100*day, 'bc', bcv);
[~, states_v] = simulateScheduleAD(st0_v, model_v, sched_v);
p_grav = states_v{1}.pressure;
gravity reset

save(out_file, 'T_op', 'p_step1', 's_step1', 'p_step5', 's_step5', ...
     'qWs_step5', 'qOs_step5', 'bhp_step5', 'p_grav', '-v7');
fprintf('Exported Step 11-15 oracle to %s\n', out_file);
