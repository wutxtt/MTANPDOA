%%
clc;
clear;
close all;
%%%%%
% dataNames = {'GLIOMA','Leukemia1','9Tumor','Brain1','Carcinom','nci9','Brain2','Leukemia2','11Tumor','GLI_85','acrene','tumors_C','DLBCL'};
% dataNames = {'Brain1'};
% dataNames = {'Brain2','Leukemia2','11Tumor','GLI_85','acrene','tumors_C','DLBCL'};
% dataNames = {'fMRI90','fMRI290','fMRI390'};
% dataNames = {'madelon','Isolet','Yale','warpPIE10P','warpAR10P','orlraws10P','COIL20','ORL','BASEHOCK'};
% dataNames = {'ALLAML','CLLSUB','drivface','kits','Lung','lymphoma','Madelon','PCMAC','prostate','RELATHE','SMK_CAN_187','SRBCT','TOX_171'};
% dataNames = {'RELATHE'};
%%%%
% dataNames = {'madelon','Isolet','Yale','warpPIE10P','warpAR10P','orlraws10P','COIL20','ORL','ALLAML','CLLSUB','drivface','Lung','lymphoma','PCMAC','prostate','RELATHE','SMK_CAN_187','SRBCT','TOX_171','BASEHOCK'};
% dataNames = {'GLIOMA','Leukemia1','9Tumor','Brain1','Carcinom','nci9','Brain2','Leukemia2','11Tumor','GLI_85','acrene','tumors_C','DLBCL','madelon','Isolet','Yale','warpPIE10P','warpAR10P','orlraws10P','COIL20','ORL','ALLAML','CLLSUB','drivface','Lung','lymphoma','PCMAC','prostate','RELATHE','SMK_CAN_187','SRBCT','TOX_171','BASEHOCK'};
% dataNames = {'ALLAML','CLLSUB','drivface','Lung','lymphoma','Madelon','PCMAC','prostate','RELATHE','SMK_CAN_187','SRBCT','TOX_171'};
% dataNames = {'ALL3','ALL4','Colon','ORL_IBd','SRBCT_IBd','warpAR10P_IBd','warpPIE10P_IBd','Yale_IBd'};
dataNames = {'ALL3','ALL4','Colon','ORL_IBd','SRBCT_IBd','warpAR10P_IBd','warpPIE10P_IBd','Yale_IBd','GLIOMA','Leukemia1','9Tumor','Brain1','Carcinom','nci9','Brain2',...
    'Leukemia2','11Tumor','GLI_85','acrene','tumors_C','DLBCL','orlraws10P','COIL20','ALLAML','CLLSUB','drivface','Lung','lymphoma','PCMAC','prostate','RELATHE',...
    'SMK_CAN_187','TOX_171','BASEHOCK'};

% dataNames = {'warpPIE10P_IBd','Yale_IBd','GLIOMA','Leukemia1','9Tumor','Brain1','Carcinom','nci9','Brain2',...
%     'Leukemia2','11Tumor','GLI_85','acrene','tumors_C','DLBCL','orlraws10P','COIL20','ALLAML','CLLSUB','drivface','Lung','lymphoma','PCMAC','prostate','RELATHE',...
%     'SMK_CAN_187','TOX_171','BASEHOCK'};
% dataNames = {'11Tumor','GLI_85','acrene','tumors_C','DLBCL','orlraws10P','COIL20','ALLAML','CLLSUB','drivface','Lung','lymphoma','PCMAC','prostate','RELATHE',...
%     'SMK_CAN_187','TOX_171','BASEHOCK'};
% dataNames = {'Colon','ORL_IBd','SRBCT_IBd','warpAR10P_IBd','warpPIE10P_IBd','Yale_IBd','GLIOMA','Leukemia1','9Tumor','Brain1','Carcinom','nci9','Brain2',...
%     'Leukemia2','11Tumor','GLI_85','acrene','tumors_C','DLBCL','orlraws10P','COIL20','ALLAML','CLLSUB','drivface','Lung','lymphoma','PCMAC','prostate','RELATHE',...
%     'SMK_CAN_187','TOX_171','BASEHOCK'};
% dataNames = {'Yale'};
% dataNames = {'ORL_IBd','GLI_85','Colon'};
% dataNames = {'Colon'};


% dataNames = {'PCMAC','RELATHE','Yale','warpAR10P','Lung','GLIOMA','Leukemia2','11Tumor'};
% dataNames = {'SRBCT','lymphoma','Brain1', 'Leukemia1','Leukemia2','Lung','acrene','drivface','orlraws10P','warpAR10P'};

% dataNames = {'fMRI90'};

for dN = 1:length(dataNames)
    addpath(genpath(cd));

    all_testPF=[];
    HV_MOEA=[];

    for ci=1:20
%         rand('seed',ci);
        rng(ci, 'twister');
        FEmax = 10000;
        if ci>1
            load (strcat('result-', dataNames{dN}, '-', 'HV_PF'));
        end
        %         disp(dataName);

        load(dataNames{dN});
        X = full(X);
        [m, featNum] = size(X);
        S_ple=size(X,1);  % 计算数据集特征数和类别数
        Lei=unique(Y);
        for i=1:length(Lei)
            ind{i}=find(Y==Lei(i));
            tr_ind{i}=ind{i}(1:floor(length(ind{i})*0.7));
            train_ind(1:length(tr_ind{1,i}),i)=tr_ind{1,i};
            te_ind{i}=setxor(tr_ind{i},ind{i});
            test_ind(1:length(te_ind{1,i}),i)=te_ind{1,i};
        end
        TT=train_ind(train_ind~=0); % 划分训练集
        testData=X(setdiff(1:S_ple,TT),:);
        testLabel = Y(setdiff(1:S_ple,TT), :);
        trainData=X(TT,:);
        trainLabel = Y(TT, :);


        tic;
        t1 = clock;
         [x, err, selFeatNum, ~, history] = NPDOA_FeatureSelection(trainData, trainLabel, dataNames{dN}, 5, FEmax);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_NoOversample(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_NoFeatureCluster(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_NoMinNPDOA(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_NoNicheNPDOA(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_NoDiversity(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_NoBalanced(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_NoAuxiliary(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_DE(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_PSO(trainData, trainLabel, dataNames{dN}, 5);
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_DS(trainData, trainLabel, dataNames{dN}, 5);  %第一个审稿意见 多样性惩罚放在环境选择
%         [x, err, selFeatNum] = NPDOA_FeatureSelection_Trend(trainData, trainLabel, dataNames{dN}, 5,ci);


        %         x=logical(x);
        x=x>0.6;
        for i=1:size(x,1)
            xx=x(i,:);
            if sum(xx)>0
                fit(i,:)= fitness1(trainData(:,xx),trainLabel, testData(:,xx),testLabel,xx);
                    % 计算多分类指标
%                 [auc_val, f1_val, gmean_val] = multiclassMetrics(trainData(:,xx), trainLabel, testData(:,xx), testLabel);
                % 计算多分类指标
                [weighted_auc, weighted_f1, macro_gmean, macro_auc, macro_f1] = ...
                    enhancedMulticlassMetrics(trainData(:,xx), trainLabel, testData(:,xx), testLabel);
                
                auc_weighted_scores(i) = weighted_auc;
                auc_macro_scores(i) = macro_auc;
                f1_weighted_scores(i) = weighted_f1;
                f1_macro_scores(i) = macro_f1;
                gmean_scores(i) = macro_gmean;
            else
                fit(i,1) = 1;
                fit(i,2) = featNum;
                auc_weighted_scores(i) = 0;
                auc_macro_scores(i) = 0;
                f1_weighted_scores(i) = 0;
                f1_macro_scores(i) = 0;
                gmean_scores(i) = 0;
            end
        end
%         fit=unique(fit(:,1:2),'row');
%         testPF=fit;
%         testPF(:,2)=testPF(:,2)/featNum;
%         figure(1)
%         scatter(testPF(:,1),testPF(:,2),'r');
        [FrontNo, ~] = NDSort(fit,size(fit, 1));
        Front1 =  FrontNo' == 1;
        testPF=fit(Front1,: );
        testPF(:,2)=testPF(:,2)/featNum;
        figure(1)
        scatter(testPF(:,1),testPF(:,2),'r');
        repoint=[1,1];
        HV=Hypervolume_calculation(testPF,repoint);
        HV_MPG(ci)=HV;
        
        % 计算帕累托前沿上的平均指标
        pareto_auc_weighted = mean(auc_weighted_scores(Front1));
        pareto_auc_macro = mean(auc_macro_scores(Front1));
        pareto_f1_weighted = mean(f1_weighted_scores(Front1));
        pareto_f1_macro = mean(f1_macro_scores(Front1));
        pareto_gmean = mean(gmean_scores(Front1));
        
        % 找到最佳个体（基于测试集准确率）
        [best_acc, best_idx] = max(1 - fit(:,1));
        best_auc_weighted = auc_weighted_scores(best_idx);
        best_auc_macro = auc_macro_scores(best_idx);
        best_f1_weighted = f1_weighted_scores(best_idx);
        best_f1_macro = f1_macro_scores(best_idx);
        best_gmean = gmean_scores(best_idx);

        mean_HV_MPG=mean(HV_MPG);
        std_HV_MPG=std(HV_MPG);
        Acc=1-testPF(:,1);
        Acc=max(Acc);
        solution = x(Front1,:);
        fprintf('\n Accuracy: %g %%',Acc*100);
        ACC_MPG(ci)=Acc;
        
       % 显示详细结果
        fprintf('\n========== 算法性能评估 ==========\n');
        fprintf('帕累托前沿统计:\n');
        fprintf(' HV: %.4f\n', HV);
        fprintf(' 加权平均AUC: %.4f\n', pareto_auc_weighted);
        fprintf(' 宏平均AUC: %.4f\n', pareto_auc_macro);
        fprintf(' 加权平均F1: %.4f\n', pareto_f1_weighted);
        fprintf(' 宏平均F1: %.4f\n', pareto_f1_macro);
        fprintf(' 宏平均G-mean: %.4f\n', pareto_gmean);
        
        fprintf('\n最佳个体统计:\n');
        fprintf(' 准确率: %.2f%%\n', best_acc*100);
        fprintf(' 加权AUC: %.4f\n', best_auc_weighted);
        fprintf(' 宏平均AUC: %.4f\n', best_auc_macro);
        fprintf(' 加权F1: %.4f\n', best_f1_weighted);
        fprintf(' 宏平均F1: %.4f\n', best_f1_macro);
        fprintf(' G-mean: %.4f\n', best_gmean);
        fprintf(' 特征数: %d\n', sum(x(best_idx, :)));

        t2 = clock;
        toc;
        time = etime(t2, t1);
        all_testPF=[all_testPF;testPF];

        save(strcat('result-', dataNames{dN}, '-', num2str(ci)), 'x', 'selFeatNum', 'Acc', 'time','testPF','HV_MPG','mean_HV_MPG','std_HV_MPG','fit','solution', 'auc_weighted_scores', 'auc_macro_scores', ...
     'f1_weighted_scores', 'f1_macro_scores', 'gmean_scores', ...
     'pareto_auc_weighted', 'pareto_auc_macro', ...
     'pareto_f1_weighted', 'pareto_f1_macro', 'pareto_gmean', ...
     'best_auc_weighted', 'best_auc_macro', ...
     'best_f1_weighted', 'best_f1_macro', 'best_gmean');
        save(strcat('result-', dataNames{dN}, '-HV_PF'), 'HV_MPG','mean_HV_MPG','std_HV_MPG','all_testPF','ACC_MPG');
        ind={};
        tr_ind={};
        train_ind=[];
        te_ind={};
        test_ind=[];
        xx=[];
        fit=[];
        all_testPF=[];



    end


    load (strcat('result-', dataNames{dN}, '-', 'HV_PF'));
    % dataNames = {'Brain2'};
    [all_FrontNo, ~] = NDSort(all_testPF,size(all_testPF, 1));
    all_Front1 = all_FrontNo' == 1;
    all_run_testPF=all_testPF(all_Front1,: );
    save(strcat('MOEA-', dataNames{dN},'-ACC'), 'ACC_MPG');
    save(strcat('MOEA-',dataNames{dN}, '-HV'), 'mean_HV_MPG','std_HV_MPG','HV_MPG');
    save(strcat('MOEA-',dataNames{dN}, 'testPF'), 'all_run_testPF','all_testPF');
end
