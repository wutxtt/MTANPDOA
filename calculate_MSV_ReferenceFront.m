function [msvValues, groupInfo] = calculate_MSV_ReferenceFront(algorithmSolutions, algorithmPFs, nTest)
% MSV with the joint empirical nondominated reference front.
% Independent implementation of the class-wise ratio form in Agrawal et al.
% (2023), using a joint first front as described by Guo et al. (2025)
% and Liang et al. (2025). This is not author-supplied source code.
tol=1e-8; A=numel(algorithmSolutions);
msvValues=zeros(1,A); groupInfo=zeros(0,3+A);
allMasks=[]; allCorrect=[]; owners=[];
assert(numel(algorithmPFs)==A&&isscalar(nTest)&&nTest>0&&nTest==floor(nTest));
for a=1:A
    B=algorithmSolutions{a}; P=algorithmPFs{a};
    if isempty(B), continue; end
    assert(size(P,2)==2&&all(B(:)==0|B(:)==1)&&all(isfinite(P(:)))&&all(P(:)>=0&P(:)<=1));
    B=logical(B);
    D=size(B,2); errors=P(:,1)*nTest;
    assert(size(B,1)==size(P,1)&&all(abs(errors-round(errors))<tol));
    assert(all(abs(P(:,2)-sum(B,2)/D)<tol));
    allMasks=[allMasks;B]; allCorrect=[allCorrect;nTest-round(errors)]; owners=[owners;repmat(a,size(B,1),1)]; %#ok<AGROW>
end
if isempty(allMasks), return; end
[U,ia,ic]=unique(allMasks,'rows'); C=allCorrect(ia);
assert(all(C(ic)==allCorrect));
membership=false(size(U,1),A); membership(sub2ind(size(membership),ic,owners))=true;
[keys,~,gid]=unique([C,sum(U,2)],'rows');
% The first front maximizes the correct count while minimizing subset size.
% Sort by increasing feature count, then decreasing accuracy. A point is
% nondominated precisely when its correct count strictly exceeds the best
% value previously seen. This operates on all objective keys, including
% singletons, before non-singleton equivalence classes are selected.
[~,order]=sortrows([keys(:,2),-keys(:,1)],[1 2]);
front=false(size(keys,1),1); bestCorrect=-Inf;
for i=1:numel(order)
    g=order(i);
    if keys(g,1)>bestCorrect, front(g)=true; bestCorrect=keys(g,1); end
end
for g=find(front)'
    ix=gid==g; total=nnz(ix);
    if total<2, continue; end
    counts=sum(membership(ix,:),1);
    msvValues=msvValues+counts/total;
    groupInfo(end+1,:)=[keys(g,:),total,counts]; %#ok<AGROW>
end
end
