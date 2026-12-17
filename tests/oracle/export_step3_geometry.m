% export_step3_geometry.m
% Generates golden reference outputs from MRST-2026a for Step 3 (computeGeometry).
%
% Usage:
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_step3_geometry.m')"

out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'step3_oracle.mat');

g1 = computeGeometry(cartGrid(5, 10));
g2 = computeGeometry(cartGrid([3, 2], [6, 4]));
g3 = computeGeometry(cartGrid([2, 3, 2], [4, 9, 6]));

x = [0, 1, 3, 6];
y = [0, 2, 5];
z = [0, 2, 6];
[X, Y] = ndgrid(x, y);
dz = 0.5 * sin(X) .* cos(Y);
gw = computeGeometry(tensorGrid(x, y, z, 'depthz', dz));

save(out_file, 'g1', 'g2', 'g3', 'gw', '-v7');

fprintf('Exported Step 3 oracle to %s\n', out_file);
