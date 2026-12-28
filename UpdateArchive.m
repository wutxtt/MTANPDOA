function [archive, archiveObjs] = UpdateArchive(pop, fit, archive, archiveObjs, archiveNum)
%% 更新存档函数

[FrontNo, ~] = NDSort(fit, size(fit, 1));
% idx = min(fit(:, 1)) == fit(:, 1);
% idx = idx | FrontNo' == 1;
idx = FrontNo' == 1;
archive = [archive; pop(idx, :)];
archiveObjs = [archiveObjs; fit(idx, :)];
% [archive, archiveObjs] = duplicate(archive, archiveObjs);
[~,keep] = unique(archive > 0.6,'rows','stable');
archive = archive(keep,:);
archiveObjs = archiveObjs(keep,:);

if size(archive, 1) > archiveNum
    [FrontNo, MaxFNo] = NDSort(archiveObjs, archiveNum);
    Next = FrontNo < MaxFNo;
    CrowdDis = CrowdingDistance(archiveObjs, FrontNo);
    Last = find(FrontNo == MaxFNo);
    [~, Rank] = sort(CrowdDis(Last), 'descend');
    Next(Last(Rank(1:archiveNum - sum(Next)))) = true;
    archive = archive(Next, :);
    archiveObjs = archiveObjs(Next, :);
end
end
