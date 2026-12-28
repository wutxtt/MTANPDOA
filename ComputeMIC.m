function mic = ComputeMIC(x, y)
    % 输入：x,y为列向量
    % 输出：MIC值
    
    % 确保输入为行向量
    x = x(:)';  % 强制转换为行向量
    y = y(:)';

    % 数据标准化
    x = (x - mean(x)) / std(x);
    y = (y - mean(y)) / std(y);
    
    % 调用minepy
    result = mine(x, y);
    mic = result.mic;
end