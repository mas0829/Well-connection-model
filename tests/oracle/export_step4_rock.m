% export_step4_rock.m
% Generates golden reference outputs from MRST-2026a for Step 4 (rock.py).
%
% Usage:
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_step4_rock.m')"

out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'step4_oracle.mat');

g1 = computeGeometry(cartGrid(4, 8));
g2 = computeGeometry(cartGrid([3, 2], [6, 4]));
g3 = computeGeometry(cartGrid([2, 2, 2], [4, 6, 8]));

r1 = makeRock(g1, 100*milli*darcy, 0.25);
[K1, r1_idx, c1_idx] = permTensor(r1, 1);
pv1 = poreVolume(g1, r1);

r2_iso = makeRock(g2, 50*milli*darcy, 0.2);
[K2_iso, r2_idx, c2_idx] = permTensor(r2_iso, 2);

r2_diag = makeRock(g2, [100, 20]*milli*darcy, 0.25);
[K2_diag, ~, ~] = permTensor(r2_diag, 2);

r2_full = makeRock(g2, [100, 15, 40]*milli*darcy, 0.3, 'ntg', 0.8);
[K2_full, ~, ~] = permTensor(r2_full, 2);
pv2_ntg = poreVolume(g2, r2_full);

k3_het = bsxfun(@times, (1:8)', [100, 10, 5, 80, 2, 25]) * milli * darcy;
poro3 = linspace(0.15, 0.30, 8)';
ntg3 = linspace(0.6, 1.0, 8)';
r3_full = makeRock(g3, k3_het, poro3, 'ntg', ntg3);
[K3_full, r3_idx, c3_idx] = permTensor(r3_full, 3);
pv3 = poreVolume(g3, r3_full);

save(out_file, ...
     'r1', 'K1', 'r1_idx', 'c1_idx', 'pv1', ...
     'r2_iso', 'K2_iso', 'r2_idx', 'c2_idx', ...
     'r2_diag', 'K2_diag', 'r2_full', 'K2_full', 'pv2_ntg', ...
     'r3_full', 'K3_full', 'r3_idx', 'c3_idx', 'pv3', '-v7');

fprintf('Exported Step 4 oracle to %s\n', out_file);
