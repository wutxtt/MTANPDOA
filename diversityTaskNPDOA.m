function newPop = diversityTaskNPDOA(pop, objs, stage)
%% 多样性任务NPDOA算子 - 强调特征组合多样性

[popSize, dim] = size(pop);
newPop = zeros(size(pop));

% 动态参数调整（强调多样性）
% decayRate = 1 - (gen/maxIt)^2;
% alpha = 0.6 * decayRate;  % 减弱吸引子引导
% beta = 0.4 + 0.1*(gen/maxIt);  % 增强群体多样性保持
% thr = 0.8 - 0.2*stage;  % 提高阈值，选择更独特特征
alpha = 0.7;
% beta = 0.3;
thr = 0.7;
beta = 0.4;

% 多样性增强的小生境划分
% [subPops, activeFeatures] = diversityEnhancedPartition(pop, objs, stage, rankMIC);
subPops = diversityEnhancedPartition(pop, objs, stage);

for i = 1:length(subPops)
    subPop_indices = subPops{i};
    if isempty(subPop_indices)
        continue;
    end
    
    subPop = pop(subPop_indices, :);
    subObj = objs(subPop_indices, :);
    subSize = length(subPop_indices);
    
    % 多样性导向的吸引子选择
    [FrontNo, ~] = NDSort(subObj, subSize);
    attractors = [];
    diversityScores = calculateFeatureDiversity(subPop);
    % 选择具有独特特征模式的个体作为吸引子
    for level = 1:min(3, max(FrontNo))
        levelIdx = find(FrontNo == level);
        if ~isempty(levelIdx)
            % 基于特征模式独特性排序
            [~, idx] = sort(diversityScores(levelIdx), 'descend');
            numSelect = min(2, length(levelIdx));
            attractors = [attractors; subPop(levelIdx(idx(1:numSelect)), :)];
        end
    end
    
    % 神经动力学更新（增强多样性）
    numSelect = size(attractors, 1);
    if numSelect > 0
        % 随机选择吸引子以促进多样性
        attractorIdx = randi(numSelect, subSize, 1);
        attractorMatrix = attractors(attractorIdx, :);
       % 只在小生境内选择频率低于 0.3 的坐标上加噪声
        baseIntensity = 0.3 * exp(-stage/0.4);
        featureFreq = mean(subPop > 0.6,1);
        lowFreqFeatures = find(featureFreq < 0.3);
        n = floor(0.1*numel(lowFreqFeatures));
        
        noiseMatrix = zeros(size(subPop));
        if n > 0
            for k = 1:subSize
                idx = lowFreqFeatures(randperm(numel(lowFreqFeatures),n));
                noiseMatrix(k,idx) = baseIntensity * randn(1,n);
            end
        end
        noiseMatrix = max(noiseMatrix, 0);
        
        % 神经群动力学更新公式（多样性导向）
        delta = attractorMatrix - subPop;
        offspring = subPop + ...
            alpha * rand(subSize,dim) .* delta + ...
            beta * (mean(subPop,1) - subPop) + ...
            noiseMatrix;
        
        % 特征数量多样性保持
        offspring = max(offspring, 0);
        
       
        newPop(subPop_indices, :) = offspring;
    else
        newPop(subPop_indices, :) = subPop;
    end
end

end

function subPops = diversityEnhancedPartition(population, objs, stage)
%% 特征子集的 Jaccard 距离与归一化目标的余弦距离
N = size(population,1);
L = min(N,max(5,ceil(8*(1-stage))));
if N == 1
    subPops = {1};
    return;
end

binary_pop = double(population > 0.6);
jaccard_dist = pdist(binary_pop,'jaccard');
jaccard_dist(isnan(jaccard_dist)) = 0; % 两个空集
normObj = (objs-min(objs,[],1)) ./ (max(objs,[],1)-min(objs,[],1)+eps);
% 归一化后若出现零向量，令两个零向量距离为 0，零与非零的距离为 1
normObj = [normObj, double(~any(normObj,2))];
cosine_dist = pdist(normObj,'cosine');
combined_dist = (jaccard_dist+cosine_dist)/2;
Z = linkage(combined_dist,'average');
cluster_idx = cluster(Z,'maxclust',L);

% 构建子群
subPops = cell(L, 1);
for i = 1:L
    cluster_members = find(cluster_idx == i);
    if ~isempty(cluster_members)
        subPops{i} = cluster_members;
    end
end

% 移除空群
subPops = subPops(~cellfun(@isempty, subPops));

% 确保至少有一个子群
if isempty(subPops)
    subPops = {1:N};
end

fprintf('多样性划分: 将 %d 个个体划分为 %d 个多样性子群\n', N, length(subPops));
end

function diversityScores = calculateFeatureDiversity(population)
%% 计算种群中个体的特征模式多样性得分

[popSize, dim] = size(population);
binary_pop = population > 0.6;
diversityScores = zeros(popSize, 1);

if popSize < 2
    diversityScores = ones(popSize, 1);
    return;
end

for i = 1:popSize
    % 计算当前个体与其他个体的平均不相似度
    similarities = zeros(popSize-1, 1);
    count = 0;
    
    for j = 1:popSize
        if i ~= j
            count = count + 1;
            intersection = sum(binary_pop(i, :) & binary_pop(j, :));
            union_val = sum(binary_pop(i, :) | binary_pop(j, :));
            if union_val > 0
                similarities(count) = intersection / union_val;
            else
                similarities(count) = 0;
            end
        end
    end
    
    % 多样性得分 = 1 - 平均相似度
    diversityScores(i) = 1 - mean(similarities);
end
end