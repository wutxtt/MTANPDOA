function [fit,raw] = CalcObjs(data, label, X, indices, taskType, balancedData, balancedLabel, raw)
%% 多任务目标计算函数
% 新增参数: taskType-任务类型, balancedData-平衡数据, balancedLabel-平衡标签

if nargin < 5
    taskType = 1; % 默认主任务
end

X = X > 0.6;

m = size(X,1);
if nargin < 8
    raw = nan(m,2);
end
% 已评价的个体可以直接沿用分类误差，只有新子代和迁入个体需要重新做五折验证
for i = find(isnan(raw(:,1)))'
    if taskType == 2
        raw(i,:) = KNN(data, label, X(i,:), indices, balancedData, balancedLabel);
    else
        raw(i,:) = KNN(data, label, X(i,:), indices);
    end
end
fit = raw;
if taskType == 3
    % 种群变化后重新计算最大 Jaccard 相似度，保留已算出的分类误差
    for i = 1:m
        fit(i,1) = raw(i,1) + 0.1 * calculateDiversityPenalty(X(i,:), X);

    end

end

end

function fit = KNN(data, label, X, indices, balancedData, balancedLabel)
% 同一折上三个任务共用原始验证样本
% LOOCV
% KNN, k = 1
k=5;
if sum(X) > 0
%     k_z=5;
%     indices = crossvalind('Kfold', size(data,1), k_z);
E = zeros(1,max(indices));
   for i = 1:max(indices)
        testIdx = indices == i;
        if nargin == 6
            xtrain = balancedData{i};
            ytrain = balancedLabel{i};
        else
            xtrain = data(~testIdx,:);
            ytrain = label(~testIdx);
        end
        xvalid = data(testIdx,:);
        yvalid = label(testIdx);
        
        My_Model = fitcknn(xtrain(:,X),ytrain,'NumNeighbors',k);
        % Prediction
        pred     = predict(My_Model,xvalid(:,X));
        % Accuracy
        Acc      = sum(pred == yvalid) / length(yvalid);
        % Error rate
        E(i) =1 - Acc;
    end
    error = mean(E);
    fit = [error, sum(X)];
    
else
    fit = [1, size(data, 2)];
end
end

function penalty = calculateDiversityPenalty(individual, population)
% 计算个体与种群的相似度惩罚
if size(population, 1) <= 1
    penalty = 0;
    return;
end

individual_bin = individual > 0.6;
population_bin = population > 0.6;

% 移除当前个体
otherIndividuals = population_bin;
if size(population, 1) > 1
    currentIdx = find(ismember(population_bin, individual_bin, 'rows'), 1);
    if ~isempty(currentIdx)
        otherIndividuals(currentIdx, :) = [];
    end
end

if isempty(otherIndividuals)
    penalty = 0;
    return;
end

% 计算Jaccard相似度
similarities = zeros(size(otherIndividuals, 1), 1);
for i = 1:size(otherIndividuals, 1)
    intersection = sum(individual_bin & otherIndividuals(i, :));
    union_val = sum(individual_bin | otherIndividuals(i, :));
    if union_val > 0
        similarities(i) = intersection / union_val;
    end
end

% 惩罚与最相似个体的相似度
if ~isempty(similarities)
    penalty = max(similarities);
else
    penalty = 0;
end
end


function fit = SVM_Classifier(data, label, X, indices)
%% 支持向量机(SVM)分类器评估
% 接口与 CalcObjs.m 中的 KNN 子函数完全一致，可直接替换
%   fit(i,:) = KNN(data, label, X(i,:), indices);
% 为
%   fit(i,:) = SVM_Classifier(data, label, X(i,:), indices);
% 输入：
%   data    : 样本 x 特征矩阵
%   label   : 样本 x 1 标签
%   X       : 二进制(逻辑)特征选择向量，长度 = size(data,2)
%   indices : 5 折交叉验证索引（length = size(data,1)，取值 1~5）
% 输出：
%   fit     : 1x2 行向量 [平均五折错误率, 所选特征数]
% 说明：
%   多分类采用 fitcecoc(一对一无外码错误纠正码 + RBF核，KernelScale=auto)，
%   每个折内用训练集均值/方差做标准化（避免数据泄漏）。
%   只依赖 Statistics and Machine Learning Toolbox（与 fitcknn 同一工具箱）。

% 若未选任何特征，与 KNN 行为保持一致
if sum(X) > 0
    E = zeros(1, 5);
    for i = 1:5
        testIdx  = indices == i;
        trainIdx = ~testIdx;

        xtrain = data(trainIdx, :);   % 训练数据
        xvalid = data(testIdx, :);    % 验证数据
        ytrain = label(trainIdx);
        yvalid = label(testIdx);

        % 每折内标准化（拟合训练集统计量，应用到验证集）
        mu = mean(xtrain(:, X), 1);
        sd = std(xtrain(:, X), 0, 1);
        sd(sd == 0) = 1;
        xTr = (xtrain(:, X) - mu) ./ sd;
        xVa = (xvalid(:, X) - mu) ./ sd;

        % 多分类 SVM（默认 one-vs-one 编码；超高维建议改用 'linear' 核提速）
        My_Model = fitcecoc(xTr, ytrain, ...
            'Learners', templateSVM('KernelFunction', 'linear', 'Solver', 'SMO', ...
                                   'KKTTolerance', 1e-2, 'IterationLimit', 100), ...
            'Coding', 'onevsone');
        pred = predict(My_Model, xVa);
        E(i) = 1 - sum(pred == yvalid) / length(yvalid);
    end
    fit = [mean(E), sum(X)];
else
    fit = [1, size(data, 2)];
end
end


function fit = MLP_Classifier(data, label, X, indices)
%% 多层感知机(MLP)分类器评估
% 接口与 CalcObjs.m 中的 KNN 子函数完全一致，可直接替换
%   fit(i,:) = KNN(data, label, X(i,:), indices);
% 为
%   fit(i,:) = MLP_Classifier(data, label, X(i,:), indices);
% 输入：
%   data    : 样本 x 特征矩阵
%   label   : 样本 x 1 标签
%   X       : 二进制(逻辑)特征选择向量，长度 = size(data,2)
%   indices : 5 折交叉验证索引（length = size(data,1)，取值 1~5）
% 输出：
%   fit     : 1x2 行向量 [平均五折错误率, 所选特征数]
% 说明：
%   采用 fitcnet（Statistics and Machine Learning Toolbox，与 fitcknn 同一工具箱，
%   无需 Deep Learning Toolbox），默认单隐层(最小尺度网络由工具箱自动选定)、
%   ReLU 激活，每个折内用训练集均值/方差标准化（避免数据泄漏）。

% 若未选任何特征，与 KNN 行为保持一致
if sum(X) > 0
    E = zeros(1, 5);
    for i = 1:5
        testIdx  = indices == i;
        trainIdx = ~testIdx;

        xtrain = data(trainIdx, :);   % 训练数据
        xvalid = data(testIdx, :);    % 验证数据
        ytrain = label(trainIdx);
        yvalid = label(testIdx);

        % 每折内标准化（拟合训练集统计量，应用到验证集）
        mu = mean(xtrain(:, X), 1);
        sd = std(xtrain(:, X), 0, 1);
        sd(sd == 0) = 1;
        xTr = (xtrain(:, X) - mu) ./ sd;
        xVa = (xvalid(:, X) - mu) ./ sd;

        % 多层感知机（自动确定的最小网络规模）
        My_Model = fitcnet(xTr, ytrain);
        pred = predict(My_Model, xVa);
        E(i) = 1 - sum(pred == yvalid) / length(yvalid);
    end
    fit = [mean(E), sum(X)];
else
    fit = [1, size(data, 2)];
end
end