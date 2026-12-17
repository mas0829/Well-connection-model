% export_step5_7_core.m
% Golden reference outputs from MRST-2026a for Steps 5-7 (trans, bc, well, state).
%
% Usage:
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_step5_7_core.m')"

out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'step5_7_oracle.mat');

gravity reset on
G = computeGeometry(cartGrid([4, 3, 2], [40, 30, 20]));
rock = makeRock(G, [100, 50, 10]*milli*darcy, 0.25, 'ntg', 0.8);

T_xyz = computeTrans(G, rock, 'K_system', 'xyz');
T_loc = computeTrans(G, rock, 'K_system', 'loc_xyz');

bc = pside([], G, 'West', 200*barsa, 'sat', [1, 0]);
bc = fluxside(bc, G, 'East', -10*meter^3/day, 'sat', [0, 1]);
src = addSource([], [1, G.cells.num], [5, -5]*meter^3/day, 'sat', [1, 0]);

W = verticalWell([], G, rock, 1, 1, 1:2, 'Type', 'rate', 'Val', 100*meter^3/day, ...
                 'Radius', 0.1, 'Comp_i', [1, 0], 'Name', 'INJ1');
W = verticalWell(W, G, rock, 4, 3, [], 'Type', 'bhp', 'Val', 100*barsa, ...
                 'Radius', 0.125, 'Comp_i', [0, 1], 'Name', 'PROD1');

state = initState(G, W, 150*barsa, [0.2, 0.8]);
gravity reset

save(out_file, 'T_xyz', 'T_loc', 'bc', 'src', 'W', 'state', '-v7');
fprintf('Exported Step 5-7 oracle to %s\n', out_file);
