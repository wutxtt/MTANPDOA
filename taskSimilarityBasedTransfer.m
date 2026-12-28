function [taskPopulations, taskObjs, raw, r] = taskSimilarityBasedTransfer(...
    taskPopulations, taskObjs, raw, data, label, indices, stage, balancedData, balancedLabel, B)
% [taskPopulations, taskObjs, taskSimilarity] = taskSimilarityBasedTransfer(...
%% 基于任务相似度的知识迁移机制

numTasks = length(taskPopulations);
r = 0;
% 所有迁出个体都来自本轮迁移开始前的种群
sourcePopulations = taskPopulations;
sourceObjectives = taskObjs;
similarityThreshold = 0.4 + 0.2 * stage;

% 计算任务间相似度（目标空间分布 + 特征模式）
taskSimilarity = computeTaskSimilarity(taskPopulations, taskObjs);

fprintf('任务相似度矩阵:\n');
for i = 1:numTasks
    fprintf('任务%d: ', i);
    for j = 1:numTasks
        fprintf('%.3f ', taskSimilarity(i,j));
    end
    fprintf('\n');
end

for targetTask = 1:numTasks
    migrants = [];
    sourceTasks = [];
    
    for sourceTask = 1:numTasks
        if sourceTask ~= targetTask
            % 基于相似度阈值的迁移触发 0.4+0.2*stage
%             similarityThreshold = 0.4 + 0.2 * stage; % 随进化增加阈值
%             similarityThreshold = 0; % 随进化增加阈值

            
            if taskSimilarity(targetTask, sourceTask) > similarityThreshold && r < B
                % 选择迁移个体
                sourcePop = sourcePopulations{sourceTask};
                sourceObjs = sourceObjectives{sourceTask};
                sourceSize = size(sourcePop, 1);
                
                % 迁移数量基于相似度和种群大小

                migrateNum = min(B-r, ceil(0.15*sourceSize));
%                 baseMigrateRate = 0.15;
%                 similarityBonus = 0.1 * (taskSimilarity(targetTask, sourceTask) - similarityThreshold);
%                 migrateRate = min(0.25, baseMigrateRate + similarityBonus);
%                 migrateNum = max(1, ceil(migrateRate * sourceSize));
                
                % 基于帕累托前沿选择优质个体
                [FrontNo, ~] = NDSort(sourceObjs, sourceSize);
                front1Idx = find(FrontNo == 1);
                
                if length(front1Idx) >= migrateNum
                    % 从第一前沿选择
                    migrateIdx = front1Idx(1:migrateNum);
                else
                    % 补充其他前沿的个体
%                     [~, sortedIdx] = sort(sourceObjs(:,1));
                    % 先保留整个第一前沿，用后续前沿补足名额
                    [~, sortedIdx] = sort(FrontNo,'ascend');
                    migrateIdx = sortedIdx(1:migrateNum);
                end
                
                migrants = [migrants; sourcePop(migrateIdx, :)];
                sourceTasks = [sourceTasks; repmat(sourceTask, length(migrateIdx), 1)];
                
                % 迁入个体统一在目标任务中重评
                r = r + numel(migrateIdx);
            end
        end
    end
    
    % 融入目标种群
    if ~isempty(migrants)
       taskPopulations{targetTask} = [taskPopulations{targetTask}; migrants];
        raw{targetTask} = [raw{targetTask}; nan(size(migrants,1),2)];
        [taskObjs{targetTask},raw{targetTask}] = CalcObjs(data,label, ...
            taskPopulations{targetTask},indices,targetTask,balancedData,balancedLabel,raw{targetTask});
        
        % 统计迁移效果
        migratedFrom = unique(sourceTasks);
        for s = migratedFrom'
            count = sum(sourceTasks == s);
            fprintf('任务 %d <- 任务 %d: 迁移了 %d 个个体 (相似度: %.3f)\n', ...
                targetTask, s, count, taskSimilarity(targetTask, s));
        end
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
            
            if ~isempty(objs_i) && ~isempty(objs_j) && size(objs_i, 1) > 0 && size(objs_j, 1) > 0
                % 归一化目标值
                min_objs_i = min(objs_i);
                max_objs_i = max(objs_i);
                min_objs_j = min(objs_j);
                max_objs_j = max(objs_j);
                
                norm_objs_i = (objs_i - min_objs_i) ./ (max_objs_i - min_objs_i + eps);
                norm_objs_j = (objs_j - min_objs_j) ./ (max_objs_j - min_objs_j + eps);
                
                % 计算目标空间分布的相似度
                centroid_i = mean(norm_objs_i, 1);
                centroid_j = mean(norm_objs_j, 1);
                obj_similarity = 1 / (1 + norm(centroid_i - centroid_j));
                
                % 基于特征选择模式的相似度
                pop_i = taskPopulations{i};
                pop_j = taskPopulations{j};
                
                if ~isempty(pop_i) && ~isempty(pop_j) && size(pop_i, 1) > 0 && size(pop_j, 1) > 0
                    % 使用采样方法解决维度不匹配问题
                    min_pop_size = min(size(pop_i, 1), size(pop_j, 1));
                    
                    % 从较大的种群中随机采样，使两个种群大小一致
                    if size(pop_i, 1) > min_pop_size
                        sample_idx_i = randperm(size(pop_i, 1), min_pop_size);
                        binary_i = double(pop_i(sample_idx_i, :) > 0.6);
                    else
                        binary_i = double(pop_i > 0.6);
                    end
                    
                    if size(pop_j, 1) > min_pop_size
                        sample_idx_j = randperm(size(pop_j, 1), min_pop_size);
                        binary_j = double(pop_j(sample_idx_j, :) > 0.6);
                    else
                        binary_j = double(pop_j > 0.6);
                    end
                    
                    % 确保维度匹配
                    if size(binary_i, 1) == size(binary_j, 1) && size(binary_i, 2) == size(binary_j, 2)
                        % Jaccard相似度
                        intersection = sum(binary_i & binary_j, 2);
                        union_val = sum(binary_i | binary_j, 2);
                        valid_indices = union_val > 0; % 避免除以0
                        
                        if sum(valid_indices) > 0
                            jaccardSim = mean(intersection(valid_indices) ./ union_val(valid_indices));
                        else
                            jaccardSim = 0;
                        end
                        
                        
%                         similarity(i,j) = 0.6 * obj_similarity + 0.4 * jaccardSim;
                        similarity(i,j) = 0.5 * obj_similarity + 0.5 * jaccardSim;
                    else
                        similarity(i,j) = obj_similarity;
                    end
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
