% export_step8_10_incomp.m
% Golden reference outputs from MRST-2026a for Steps 8-10 (incompTPFA + transport).
%
% Usage:
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_step8_10_incomp.m')"

mrstModule add incomp
out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'step8_10_oracle.mat');

gravity reset off
G = computeGeometry(cartGrid([10, 10, 1], [100, 100, 10]));
rock = makeRock(G, 100*milli*darcy, 0.2);
T = computeTrans(G, rock);
fluid = initSimpleFluid('mu', [1, 5]*centi*poise, 'rho', [1000, 800], 'n', [2, 2]);

W = verticalWell([], G, rock, 1, 1, 1, 'Type', 'rate', 'Val', 0.01, ...
                 'Radius', 0.1, 'Comp_i', [1, 0], 'Name', 'I1');
W = verticalWell(W, G, rock, 10, 10, 1, 'Type', 'bhp', 'Val', 100*barsa, ...
                 'Radius', 0.1, 'Comp_i', [0, 1], 'Name', 'P1');

state = initState(G, W, 100*barsa, [0.2, 0.8]);
state_p = incompTPFA(state, G, T, fluid, 'wells', W);
state_imp = implicitTransport(state_p, G, 50*day, rock, fluid, 'wells', W);

save(out_file, 'state_p', 'state_imp', '-v7');
fprintf('Exported Step 8-10 oracle to %s\n', out_file);
