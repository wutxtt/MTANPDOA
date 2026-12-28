function newPop = balancedTaskNPDOA(pop, objs, stage, rankMIC)
%% 平衡化任务NPDOA算子 - 针对平衡数据的优化

[popSize, dim] = size(pop);
newPop = zeros(size(pop));

% 动态参数调整（偏向平衡数据特性）
% decayRate = 1 - (gen/maxIt)^2;
% alpha = 0.8 * decayRate;  % 增强吸引子引导（平衡数据需要更强引导）
% beta = 0.2 + 0.3*(gen/maxIt);  % 增强群体协作
% thr = 0.6 - 0.2*stage;  % 降低阈值，选择更多特征
alpha = 0.7;
% beta = 0.3;
thr = 0.7;
beta = 0.4;

% 小生境划分
% [subPops, activeFeatures] = M2HashPartition(pop, objs, [], stage, rankMIC);
subPops = {1:popSize};

for i = 1:length(subPops)
    subPop_indices = subPops{i};
    if isempty(subPop_indices)
        continue;
    end
    
    subPop = pop(subPop_indices, :);
    subObj = objs(subPop_indices, :);
    subSize = length(subPop_indices);
    
%     % 强调少数类识别能力的吸引子选择
%     try
%         [FrontNo, ~] = NDSort(subObj, subSize);
%         crowdDis = CrowdingDistance(subObj, FrontNo);
%         
%         attractors = [];
%         numAttractors = min(6, ceil(4 + 2*(1-stage))); % 增加吸引子数量
%         
%         % 优先选择在平衡数据上表现好的个体
%         for level = 1:min(2, max(FrontNo)) % 只考虑前两层的吸引子
%             levelIdx = find(FrontNo == level);
%             if ~isempty(levelIdx)
%                 [~, idx] = sort(crowdDis(levelIdx), 'descend');
%                 numSelect = min(numAttractors, length(levelIdx));
%                 attractors = [attractors; subPop(levelIdx(idx(1:numSelect)), :)];
%             end
%         end
%         
%         if isempty(attractors)
%             attractors = mean(subPop, 1);
%         end
%     catch
%         numAttractors = min(4, subSize);
%         attractor_idx = randperm(subSize, numAttractors);
%         attractors = subPop(attractor_idx, :);
%     end
    
    FrontNo = NDSort(subObj, subSize);
    attractors = subPop(FrontNo == 1,:);
    % 神经动力学更新（增强探索性）
    numSelect = size(attractors, 1);
    if numSelect > 0
        attractorIdx = randi(numSelect, subSize, 1);
        attractorMatrix = attractors(attractorIdx, :);
        
%         % 增强的探索性噪声（平衡数据需要更多探索）
%         baseIntensity = 0.5 * exp(-gen/(0.6*maxIt)); % 增强噪声强度
%         probActivation = min(0.3, 0.1 + 0.2*gen/maxIt); % 增加激活概率
%         
%         activeMask = subPop > 0;
%         if ~isempty(rankMIC)
%             highMIC = repmat(rankMIC' > quantile(rankMIC, 0.5), subSize, 1); % 降低MIC阈值
%         else
%             highMIC = true(size(activeMask));
%         end
%         candidateMask = activeMask | highMIC;
        
        % rankMIC 是五折平衡训练集得到的先验
        baseIntensity = 0.5 * exp(-stage/0.6);
        candidateMask = (subPop > 0) | (rankMIC' > median(rankMIC));
        noiseMatrix = zeros(size(subPop));
%         randMask = rand(size(subPop)) < probActivation;
%         noiseValues = baseIntensity * randn(size(subPop));
%         noiseMatrix(candidateMask & randMask) = noiseValues(candidateMask & randMask);
%         noiseMatrix = max(noiseMatrix, 0);
         for k = 1:subSize
            idx = find(candidateMask(k,:));
            n = floor(0.1*numel(idx));
            if n > 0
                idx = idx(randperm(numel(idx),n));
                noiseMatrix(k,idx) = baseIntensity * randn(1,n);
            end
        end
        
        % 神经群动力学更新公式（增强探索）
        delta = attractorMatrix - subPop;
        offspring = subPop + ...
               alpha * rand(subSize,dim) .* delta + ...
            beta * (mean(subPop,1) - subPop) + ...
            noiseMatrix;
        
        % 放宽特征数量限制（平衡数据可能需要更多特征）
        offspring = max(offspring, 0);
%         maxFeatures = max(ceil(dim * (0.6 - 0.3*stage)), 8); % 增加最大特征数
%         [~, sortedIdx] = sort(offspring, 2, 'descend');
%         mask = false(size(offspring));
%         for k = 1:subSize
%             if size(sortedIdx, 2) > maxFeatures
%                 mask(k, sortedIdx(k, maxFeatures+1:end)) = true;
%             end
%         end
%         offspring(mask) = 0;
        
        % 存储子代
        newPop(subPop_indices, :) = offspring;
    else
        newPop(subPop_indices, :) = subPop;
    end
end

% 在平衡数据上评估新种群
% newObjs = CalcObjs(balancedData, balancedLabel, newPop, indices, 2, balancedData, balancedLabel);
end