function [MIC] = GetMIC(x, y)
% MIC计算函数

MIC = zeros(size(x, 2), 1);
for i = 1 : size(x, 2)
    MIC(i) = ComputeMIC(x(:, i), y);
end

end

% function mic = ComputeMIC(x, y)
% % 计算MIC值
% % 输入：x,y为列向量
% % 输出：MIC值
% 
% % 确保输入为行向量
% x = x(:)';  % 强制转换为行向量
% y = y(:)';
% 
% % 数据标准化
% x = (x - mean(x)) / std(x);
% y = (y - mean(y)) / std(y);
% 
% % 调用minepy
% result = mine(x, y);
% mic = result.mic;
% end