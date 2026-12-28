function newPop = mainTaskNPDOA(pop, objs, stage, rankMIC)
%% 主任务NPDOA算子 - 标准神经群动力学优化

[popSize, dim] = size(pop);
newPop = zeros(size(pop));

% 动态参数调整（标准设置）
% decayRate = 1 - (gen/maxIt)^2;
% alpha = 0.7 * decayRate;  % 吸引子项系数
% beta = 0.3 + 0.2*(gen/maxIt);  % 群体均值项系数
% thr = 0.7 - 0.2*stage;  % 动态阈值
alpha = 0.7;
beta = 0.3;
thr = 0.7;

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
    
     % 从主任务第一前沿选择吸引子
    FrontNo = NDSort(subObj, subSize);
    attractors = subPop(FrontNo == 1,:);
    % 神经动力学更新
    numSelect = size(attractors, 1);
    if numSelect > 0
        attractorIdx = randi(numSelect, subSize, 1);
        attractorMatrix = attractors(attractorIdx, :);
        
        % 自适应噪声生成（标准强度）
%         baseIntensity = 0.4 * exp(-gen/(0.5*maxIt));
%         probActivation = min(0.25, 0.05 + 0.2*gen/maxIt);
%         baseIntensity = 0.4;  %best 0.4 beta
%         probActivation = 0.1;
        baseIntensity = 0.4 * exp(-stage/0.5);
        probActivation = min(0.25, 0.05 + 0.2*stage);
        
        activeMask = subPop > 0;
        if ~isempty(rankMIC)
            highMIC = repmat(rankMIC' > quantile(rankMIC, thr), subSize, 1);
        else
            highMIC = true(size(activeMask));
        end
        candidateMask = activeMask | highMIC;
        
        noiseMatrix = zeros(size(subPop));
        randMask = rand(size(subPop)) < probActivation;
        noiseValues = baseIntensity * randn(size(subPop));
        noiseMatrix(candidateMask & randMask) = noiseValues(candidateMask & randMask);
        noiseMatrix = max(noiseMatrix, 0);
        
        % 神经群动力学更新公式
        delta = attractorMatrix - subPop;
        offspring = subPop + ...
            alpha * delta + ...
            beta * (repmat(mean(subPop,1), subSize, 1) - subPop) + ...
            noiseMatrix;
        
         % 非负投影和特征截断
        offspring = max(offspring, 0);
        maxFeatures = max(ceil(dim * (0.5 - 0.3*stage)), 5);
        [~, sortedIdx] = sort(offspring, 2, 'descend');
        mask = false(size(offspring));
        for k = 1:subSize
            if size(sortedIdx, 2) > maxFeatures
                mask(k, sortedIdx(k, maxFeatures+1:end)) = true;
            end
        end
        offspring(mask) = 0;
        
        % 存储子代
        newPop(subPop_indices, :) = offspring;
    else
        % 如果没有吸引子，保持原样
        newPop(subPop_indices, :) = subPop;
    end
end


end