% export_step1_units_utils.m
% Generates golden reference outputs from MRST-2026a for Step 1 (units + utils).
%
% Usage (PowerShell / cmd):
%   matlab -batch "run('D:\mrst\MRST-2026a\startup.m'); run('d:\神经网络为油藏开发赋能\pymrst\tests\oracle\export_step1_units_utils.m')"

out_dir = fileparts(mfilename('fullpath'));
out_file = fullfile(out_dir, 'step1_oracle.mat');

% 1. Unit constants
u_const = struct( ...
    'pico', pico(), 'nano', nano(), 'micro', micro(), 'milli', milli(), ...
    'centi', centi(), 'deci', deci(), 'kilo', kilo(), 'mega', mega(), 'giga', giga(), ...
    'meter', meter(), 'second', second(), 'kilogram', kilogram(), ...
    'Pascal', Pascal(), 'Newton', Newton(), 'joule', joule(), 'watt', watt(), ...
    'Kelvin', Kelvin(), 'ampere', ampere(), 'volt', volt(), 'ohm', ohm(), ...
    'farad', farad(), 'siemens', siemens(), 'mol', mol(), ...
    'gram', gram(), 'tonne', tonne(), 'dalton', dalton(), ...
    'minute', minute(), 'hour', hour(), 'day', day(), 'year', year(), ...
    'barsa', barsa(), 'atm', atm(), 'poise', poise(), 'darcy', darcy(), ...
    'dyne', dyne(), 'inch', inch(), 'ft', ft(), 'litre', litre(), ...
    'gallon', gallon(), 'stb', stb(), 'pound', pound(), 'lbf', lbf(), ...
    'psia', psia(), 'btu', btu(), 'Rankine', Rankine(), 'gal', gal(), 'site', site());

% 2. Unit systems
sys_metric = getUnitSystem('METRIC');
sys_field  = getUnitSystem('FIELD');
sys_lab    = getUnitSystem('LAB');
sys_si     = getUnitSystem('SI');

% 3. Gravity state transitions
gravity reset
g_default = gravity();
gravity on
g_on_z = gravity();
gravity('x')
g_on_x = gravity();
gravity(2.0)
g_scaled = gravity();
gravity([1, 2])
g_vec2 = gravity();
gravity([1, -2, 3])
g_vec3 = gravity();
gravity(false)
g_off = gravity();
gravity reset

% 4. rldecode / rlencode / mcolon
rl_mat = [1, 2, 3, 4; 1, 2, 3, 4; 3, 4, 5, 6; 3, 3, 3, 3; 3, 3, 4, 5; 3, 3, 4, 5];
[rl_enc, rl_cnt] = rlencode(rl_mat, 1);
rl_dec = rldecode(rl_enc, rl_cnt, 1);

mc_unit = mcolon([1, 5, 10], [3, 4, 12]);
mc_pos  = mcolon([1, 10], [7, 14], [2, 3]);
mc_neg  = mcolon([10, 5], [2, 5], [-3, -1]);
mc_flt  = mcolon([0.0, 1.5], [1.0, 2.75], [0.25, 0.5]);

save(out_file, 'u_const', 'sys_metric', 'sys_field', 'sys_lab', 'sys_si', ...
     'g_default', 'g_on_z', 'g_on_x', 'g_scaled', 'g_vec2', 'g_vec3', 'g_off', ...
     'rl_mat', 'rl_enc', 'rl_cnt', 'rl_dec', ...
     'mc_unit', 'mc_pos', 'mc_neg', 'mc_flt', '-v7');

fprintf('Exported Step 1 oracle to %s\n', out_file);
