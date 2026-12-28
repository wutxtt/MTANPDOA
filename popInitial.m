function [pop, Se] = popInitial(rankMIC, N)
% 输入:
%   rankMIC : 4434x1 向量，每个特征的MIC值
%   N       : 种群规模 (默认100)
% 输出:
%   pop     : N x 4434 矩阵，初始化种群（连续编码）
%   Se      : 离散编码区域大小（此处未使用，保留接口）

% 参数设置
if nargin < 2
    N = 100; % 默认种群规模
end
featNum = length(rankMIC);
p_sparse = 0.2; % 稀疏个体比例

% 1. 划分特征：MIC前50%和后50%
% *3/10 30%  *2/5 40% /2 50% *3/5 60% *7/10 70%
[~, sortedIdx] = sort(rankMIC, 'descend');
% top50 = sortedIdx(1:floor(featNum*9/10)); % 前50%特征索引
% bottom50 = sortedIdx(floor(featNum*9/10)+1:end); % 后50%特征索引
h = min(featNum,max(2,floor(0.5*featNum)));
top50 = sortedIdx(1:h);
bottom50 = sortedIdx(h+1:end);


% top50 = sortedIdx(1:floor(featNum)); % 前50%特征索引
% bottom50 = sortedIdx(floor(featNum):end); % 后50%特征索引


% 2. 计算稀疏参数E（科学记数法系数）
D = featNum;
% sciNotation = sprintf('%.1e', D); % 转换为科学记数法字符串
% a = str2double(sciNotation(1:3)); % 提取系数（如4434 -> 4.4e3，则a=4.4）
% E = ceil(a); % E取整（示例中E=4）
E = ceil(D/10^floor(log10(D)));

% 3. 初始化种群
pop = zeros(N, featNum); 

for i = 1:N
    % 3.1 生成初始二进制个体BIN（仅在前50%特征中）
    bin = zeros(1, featNum);
    
    % 二元锦标赛选择
    numSelected = randi([1, length(top50)]); % 随机选择特征数
    for k = 1:numSelected
%         candidates = randperm(length(top50), 2); % 随机选两个特征
        candidates = randperm(length(top50),min(2,h));
        [~, maxIdx] = max(rankMIC(top50(candidates))); % 选MIC更高的
        selectedFeat = top50(candidates(maxIdx));
        bin(selectedFeat) = 1;
    end
    
    % 3.2 连续编码生成：BIN * rand[0,1]
    continuous = bin .* rand(1, featNum); % 全特征范围
    
    % 3.3 稀疏化处理（20%个体）
    if rand() < p_sparse
        % 随机保留至多E个非零特征
        nonZeroIdx = find(continuous(top50) > 0);
        if length(nonZeroIdx) > E
            killIdx = randperm(length(nonZeroIdx), length(nonZeroIdx)-E);
            continuous(top50(nonZeroIdx(killIdx))) = 0;
        end
    end
    
    % 3.4 后50%特征强制置零
    continuous(bottom50) = 0;
    
    % 3.5 存储个体
    pop(i, :) = continuous;
end

Se = length(top50); % 离散编码区域大小（示例中未实际使用）
end
