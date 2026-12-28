function [taskPopulations, taskObjs] = multitaskKnowledgeTransfer(...
    taskPopulations, taskObjs, data, label, indices, rankMIC, gen, maxIt, balancedData, balancedLabel)
%% 多任务知识迁移

numTasks = length(taskPopulations);
stage = gen / maxIt;

% 计算任务间相似度
taskSimilarity = computeTaskSimilarity(taskPopulations, taskObjs);

for targetTask = 1:numTasks
    migrants = [];
    migrantObjs = [];
    
    for sourceTask = 1:numTasks
        if sourceTask ~= targetTask && taskSimilarity(targetTask, sourceTask) > 0.4 % 降低相似度阈值
            
            % 选择迁移个体
            sourcePop = taskPopulations{sourceTask};
            sourceObjs = taskObjs{sourceTask};
            sourceSize = size(sourcePop, 1);
            migrateNum = max(1, ceil(0.15 * sourceSize)); % 迁移15%个体
            
            % 基于帕累托前沿选择优质个体
            [FrontNo, ~] = NDSort(sourceObjs, sourceSize);
            front1Idx = find(FrontNo == 1);
            
            if length(front1Idx) >= migrateNum
                % 从第一前沿选择
                migrateIdx = front1Idx(1:migrateNum);
            else
                % 补充其他前沿的个体
                [~, sortedIdx] = sort(sourceObjs(:,1)); % 按误差排序
                migrateIdx = sortedIdx(1:migrateNum);
            end
            
            migrants = [migrants; sourcePop(migrateIdx, :)];
            
            % 记录源任务的适应度值（用于参考）
            migrantObjs = [migrantObjs; sourceObjs(migrateIdx, :)];
        end
    end
    
    % 融入目标种群
    if ~isempty(migrants)
        targetPop = taskPopulations{targetTask};
        targetObjs = taskObjs{targetTask};
        targetSize = size(targetPop, 1);
        
        % 评估迁移个体在目标任务上的表现
        for i = 1:size(migrants, 1)
            switch targetTask
                case 1 % 主任务
                    migrantFit = CalcObjs(data, label, migrants(i, :), indices, 1);
                case 2 % 平衡化任务
                    migrantFit = CalcObjs(data, label, migrants(i, :), indices, 2, balancedData, balancedLabel);
                case 3 % 多样性任务
                    migrantFit = CalcObjs(data, label, migrants(i, :), indices, 3);
            end
            migrantObjs(i, :) = migrantFit;
        end
        
        % 合并种群
        combinedPop = [targetPop; migrants];
        combinedObjs = [targetObjs; migrantObjs];
        
        % 环境选择
        [selectedPop, selectedObjs] = EnvironmentalSelection(combinedPop, combinedObjs, targetSize);
        
        taskPopulations{targetTask} = selectedPop;
        taskObjs{targetTask} = selectedObjs;
        
        fprintf('任务 %d <- 任务 %d: 迁移了 %d 个个体\n', targetTask, sourceTask, size(migrants, 1));
    end
end
end

function similarity = computeTaskSimilarity(taskPopulations, taskObjs)
%% 任务相似度计算
numTasks = length(taskPopulations);
similarity = zeros(numTasks, numTasks);

for i = 1:numTasks
    for j = 1:numTasks
        if i ~= j
            % 基于目标空间分布计算相似度
            objs_i = taskObjs{i};
            objs_j = taskObjs{j};
            
            if ~isempty(objs_i) && ~isempty(objs_j)
                % 归一化目标值
                norm_objs_i = (objs_i - min(objs_i)) ./ (max(objs_i) - min(objs_i) + eps);
                norm_objs_j = (objs_j - min(objs_j)) ./ (max(objs_j) - min(objs_j) + eps);
                
                % 计算目标空间分布的相似度
                centroid_i = mean(norm_objs_i, 1);
                centroid_j = mean(norm_objs_j, 1);
                obj_similarity = 1 / (1 + norm(centroid_i - centroid_j));
                
                % 基于特征选择模式的相似度
                pop_i = taskPopulations{i};
                pop_j = taskPopulations{j};
                binary_i = double(pop_i > 0.6);
                binary_j = double(pop_j > 0.6);
                
                if ~isempty(binary_i) && ~isempty(binary_j)
                    % Jaccard相似度
                    intersection = sum(binary_i & binary_j, 2);
                    union_val = sum(binary_i | binary_j, 2);
                    jaccardSim = mean(intersection ./ (union_val + eps));
                    
                    % 综合相似度
                    similarity(i,j) = 0.6 * obj_similarity + 0.4 * jaccardSim;
                else
                    similarity(i,j) = obj_similarity;
                end
            else
                similarity(i,j) = 0;
            end
        else
            similarity(i,j) = 1; % 自身相似度为1
        end
    end
end
end