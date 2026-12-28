function [weighted_auc, weighted_f1, macro_gmean, macro_auc, macro_f1] = enhancedMulticlassMetrics(xtrain, ytrain, xvalid, yvalid)
%% 增强的多分类指标计算，特别适合不平衡数据
% 输出:
%   weighted_auc: 加权平均AUC（考虑类别不平衡）
%   weighted_f1: 加权平均F1分数
%   macro_gmean: 宏平均G-mean
%   macro_auc: 宏平均AUC
%   macro_f1: 宏平均F1分数

% 训练分类器
k = 5;
Mdl = fitcknn(xtrain, ytrain, 'NumNeighbors', k);
[pred, scores] = predict(Mdl, xvalid);

% 获取类别信息
classes = unique(ytrain);
n_classes = length(classes);

% 计算每个类别的样本权重（基于训练集）
class_weights_train = zeros(n_classes, 1);
class_weights_valid = zeros(n_classes, 1);
for i = 1:n_classes
    class_weights_train(i) = sum(ytrain == classes(i)) / length(ytrain);
    class_weights_valid(i) = sum(yvalid == classes(i)) / length(yvalid);
end

% 初始化指标存储
auc_scores = zeros(n_classes, 1);
f1_scores = zeros(n_classes, 1);
recall_scores = zeros(n_classes, 1);
precision_scores = zeros(n_classes, 1);

% 计算每个类别的指标
for i = 1:n_classes
    current_class = classes(i);
    
    % 创建二分类标签
    binary_true = (yvalid == current_class);
    binary_pred = (pred == current_class);
    
    TP = sum(binary_true & binary_pred);
    FP = sum(~binary_true & binary_pred);
    FN = sum(binary_true & ~binary_pred);
    
    % 精确率
    if (TP + FP) > 0
        precision_scores(i) = TP / (TP + FP);
    else
        precision_scores(i) = 0;
    end
    
    % 召回率
    if (TP + FN) > 0
        recall_scores(i) = TP / (TP + FN);
    else
        recall_scores(i) = 0;
    end
    
    % F1分数
    if (precision_scores(i) + recall_scores(i)) > 0
        f1_scores(i) = 2 * (precision_scores(i) * recall_scores(i)) / ...
                       (precision_scores(i) + recall_scores(i));
    else
        f1_scores(i) = 0;
    end
    
    % AUC计算（一对多方法）
    if sum(binary_true) > 0 && sum(~binary_true) > 0
        try
            % 使用当前类别的预测概率作为正类分数
            if size(scores, 2) >= i
                class_scores = scores(:, i);
            else
                % 如果分数矩阵维度不匹配，使用默认方法
                class_scores = double(binary_pred);
            end
            
            [~, ~, ~, auc_scores(i)] = perfcurve(binary_true, class_scores, true);
        catch
            auc_scores(i) = 0.5; % 如果计算失败，设为随机水平
        end
    else
        auc_scores(i) = 0.5;
    end
end

% 计算加权平均指标（考虑类别不平衡）
weighted_auc = sum(auc_scores .* class_weights_valid);
weighted_f1 = sum(f1_scores .* class_weights_valid);

% 计算宏平均指标（不考虑类别不平衡）
macro_auc = mean(auc_scores);
macro_f1 = mean(f1_scores);

% 宏平均G-mean（所有类别召回率的几何平均）
valid_recalls = recall_scores(recall_scores > 0);
if ~isempty(valid_recalls)
    macro_gmean = prod(valid_recalls) ^ (1/length(valid_recalls));
else
    macro_gmean = 0;
end

% 处理NaN值
if isnan(weighted_auc), weighted_auc = 0; end
if isnan(weighted_f1), weighted_f1 = 0; end
if isnan(macro_auc), macro_auc = 0; end
if isnan(macro_f1), macro_f1 = 0; end
if isnan(macro_gmean), macro_gmean = 0; end

% 显示详细指标
fprintf('\n多分类指标详情:\n');
for i = 1:n_classes
    fprintf('类别 %d: AUC=%.4f, F1=%.4f, 召回率=%.4f, 精确率=%.4f\n', ...
        classes(i), auc_scores(i), f1_scores(i), recall_scores(i), precision_scores(i));
end
fprintf('加权平均: AUC=%.4f, F1=%.4f\n', weighted_auc, weighted_f1);
fprintf('宏平均: AUC=%.4f, F1=%.4f, G-mean=%.4f\n', macro_auc, macro_f1, macro_gmean);
end