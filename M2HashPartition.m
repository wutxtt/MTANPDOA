function [subPops, activeFeatures] = M2HashPartition(population, objs, hashParams, stage, rankMIC)
% 简化版高效小生境划分

[N, D] = size(population);
activeFeatures = find(any(population > 0.6, 1));
if isempty(activeFeatures)
    subPops = {1:N};
    return;
end

% 动态参数
L = min(8, max(3, ceil(5 * (1-stage)))); % 随进化减少分区数

% 1. 快速目标空间聚类
normalized_objs = objs - mean(objs, 1);
try
    [~, scores] = pca(normalized_objs, 'NumComponents', 2);
    cluster_idx = kmeans(scores, L, 'MaxIter', 100);
catch
    % 如果PCA或kmeans失败，使用简单划分
    cluster_idx = mod(1:N, L) + 1;
end

% 2. 决策空间精炼
subPops = cell(L, 1);
for i = 1:L
    cluster_members = find(cluster_idx == i);
    if isempty(cluster_members)
        continue;
    end
    
    if length(cluster_members) > 1
        % 基于特征模式相似度进一步划分
        binary_pop = double(population(cluster_members, activeFeatures) > 0.6);
        
        % 检查是否有足够的样本进行聚类
        if size(binary_pop, 1) >= 2
            try
                similarity = pdist2(binary_pop, binary_pop, 'jaccard');
                
                % 使用层次聚类，但添加错误处理
                if ~any(isnan(similarity(:))) && ~any(isinf(similarity(:)))
                    sub_clusters = clusterdata(similarity, 'cutoff', 0.7, 'criterion', 'distance');
                    
                    for j = 1:max(sub_clusters)
                        sub_members = cluster_members(sub_clusters == j);
                        if length(sub_members) >= 2
                            subPops{end+1} = sub_members;
                        else
                            % 合并到主群
                            if isempty(subPops{1})
                                subPops{1} = sub_members;
                            else
                                subPops{1} = [subPops{1}; sub_members];
                            end
                        end
                    end
                else
                    % 相似度矩阵有问题，直接使用原始聚类
                    subPops{end+1} = cluster_members;
                end
            catch
                % 如果聚类失败，直接使用原始聚类
                subPops{end+1} = cluster_members;
            end
        else
            % 样本太少，直接使用原始聚类
            subPops{end+1} = cluster_members;
        end
    else
        % 单个样本，合并到主群
        if isempty(subPops{1})
            subPops{1} = cluster_members;
        else
            subPops{1} = [subPops{1}; cluster_members];
        end
    end
end

% 移除空群
subPops = subPops(~cellfun(@isempty, subPops));

% 如果所有群都为空，返回整个种群
if isempty(subPops)
    subPops = {1:N};
    return;
end

% 合并小群
min_size = max(2, N/(L*3));
finalSubPops = {};
for i = 1:length(subPops)
    if length(subPops{i}) >= min_size
        finalSubPops{end+1} = subPops{i};
    else
        % 合并到最近的大群
        if ~isempty(finalSubPops)
            try
                % 计算当前小群的中心
                small_center = mean(population(subPops{i}, :), 1);
                
                % 计算与大群中心的距离
                distances = zeros(length(finalSubPops), 1);
                for j = 1:length(finalSubPops)
                    large_center = mean(population(finalSubPops{j}, :), 1);
                    distances(j) = norm(small_center - large_center);
                end
                
                [~, nearest] = min(distances);
                finalSubPops{nearest} = [finalSubPops{nearest}; subPops{i}];
            catch
                % 如果计算失败，合并到第一个大群
                finalSubPops{1} = [finalSubPops{1}; subPops{i}];
            end
        else
            finalSubPops{1} = subPops{i};
        end
    end
end

subPops = finalSubPops;

% 最终检查：确保所有个体都被分配
assigned = false(N, 1);
for i = 1:length(subPops)
    assigned(subPops{i}) = true;
end

if ~all(assigned)
    % 如果有未分配的个体，分配到最近的群
    unassigned = find(~assigned);
    for u = 1:length(unassigned)
        individual = population(unassigned(u), :);
        min_dist = inf;
        best_group = 1;
        
        for g = 1:length(subPops)
            group_center = mean(population(subPops{g}, :), 1);
            dist = norm(individual - group_center);
            if dist < min_dist
                min_dist = dist;
                best_group = g;
            end
        end
        
        subPops{best_group} = [subPops{best_group}; unassigned(u)];
    end
end

% 确保至少有一个子群
if isempty(subPops)
    subPops = {1:N};
end

fprintf('小生境划分: 将 %d 个个体划分为 %d 个子群\n', N, length(subPops));
end