% export_step2_grid.m
% Generates golden reference outputs from MRST-2026a for Step 2 (core/grid.py).
%
% Usage:
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_step2_grid.m')"

out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'step2_oracle.mat');

g1 = cartGrid(5, 10);
g2 = cartGrid([3, 2], [6, 4]);
g3 = cartGrid([2, 3, 2], [4, 9, 6]);

dz = reshape(1:12, 4, 3);
gt = tensorGrid([0, 1, 3, 6], [0, 2, 5], [100, 102, 106], 'depthz', dz);
g3cn = cartGrid([2, 3, 2], [4, 9, 6], 'cellnodes', true);

cellno3 = gridCellNo(g3);
[li3, lj3, lk3] = gridLogicalIndices(g3);
[cf3, cfpos3] = gridCellFaces(g3, [2, 5]);
[fn3, fnpos3] = gridFaceNodes(g3, [1, 10]);

save(out_file, 'g1', 'g2', 'g3', 'gt', 'g3cn', ...
     'cellno3', 'li3', 'lj3', 'lk3', 'cf3', 'cfpos3', 'fn3', 'fnpos3', '-v7');

fprintf('Exported Step 2 oracle to %s\n', out_file);
