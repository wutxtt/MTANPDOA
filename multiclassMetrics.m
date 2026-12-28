function [auc, f1, gmean] = multiclassMetrics(xtrain, ytrain, xvalid, yvalid)
%% 计算多分类问题的AUC、F1和G-mean指标

% 训练KNN分类器
k = 5;
Mdl = fitcknn(xtrain, ytrain, 'NumNeighbors', k);

% 预测
[pred, scores] = predict(Mdl, xvalid);

% 获取类别信息
classes = unique(ytrain);
n_classes = length(classes);

% 初始化指标存储
auc_scores = zeros(n_classes, 1);
f1_scores = zeros(n_classes, 1);
recall_scores = zeros(n_classes, 1);

% 对每个类别计算一对多的指标
for i = 1:n_classes
    current_class = classes(i);
    
    % 创建二分类标签
    binary_true = (yvalid == current_class);
    binary_scores = scores(:, i);
    
    % 计算AUC（如果类别样本数足够）
    if sum(binary_true) > 0 && sum(~binary_true) > 0
        try
            [~, ~, ~, auc_scores(i)] = perfcurve(binary_true, binary_scores, true);
        catch
            auc_scores(i) = 0.5; % 如果计算失败，设为随机水平
        end
    else
        auc_scores(i) = 0.5;
    end
    
    % 计算F1和召回率
    binary_pred = (pred == current_class);
    TP = sum(binary_true & binary_pred);
    FP = sum(~binary_true & binary_pred);
    FN = sum(binary_true & ~binary_pred);
    
    % 精确率
    if (TP + FP) > 0
        precision = TP / (TP + FP);
    else
        precision = 0;
    end
    
    % 召回率
    if (TP + FN) > 0
        recall = TP / (TP + FN);
        recall_scores(i) = recall;
    else
        recall = 0;
        recall_scores(i) = 0;
    end
    
    % F1分数
    if (precision + recall) > 0
        f1_scores(i) = 2 * (precision * recall) / (precision + recall);
    else
        f1_scores(i) = 0;
    end
end

% 计算宏平均AUC和F1
auc = mean(auc_scores);
f1 = mean(f1_scores);

% 计算G-mean（所有类别召回率的几何平均）
valid_recalls = recall_scores(recall_scores > 0);
if ~isempty(valid_recalls)
    gmean = prod(valid_recalls) ^ (1/length(valid_recalls));
else
    gmean = 0;
end

% 如果G-mean为NaN，设为0
if isnan(gmean)
    gmean = 0;
end
end