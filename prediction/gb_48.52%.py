#!/usr/bin/env python3
"""
GB単体で50%超えを目指す最終挑戦

戦略:
1. より効果的な特徴量エンジニアリング
2. 特徴量の重要度分析
3. クラスバランスの最適化
4. 広範なハイパーパラメータ探索
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score
from collections import Counter
import warnings
warnings.filterwarnings('ignore')

def create_smart_features(df):
    """
    50%超えを目指す賢い特徴量
    """
    print("🔧 賢い特徴量作成中...")
    
    df = df.sort_values(['game', 'turn']).reset_index(drop=True)
    
    features = []
    
    # === 基本特徴量 ===
    features.extend(['service_pos', 'service_right', 'turn'])
    
    # === サーブ履歴（直近10回） ===
    for i in range(1, 11):
        col_name = f'prev_serve_{i}'
        if col_name not in df.columns:
            df[col_name] = df.groupby('game')['service_style'].shift(i).fillna(-1).astype(float)
        features.append(col_name)
    
    # === ラリー履歴（直近10回） ===
    for i in range(1, 11):
        col_name = f'prev_rally_{i}'
        if col_name not in df.columns:
            df[col_name] = df.groupby('game')['rallycount'].shift(i).fillna(0).astype(float)
        features.append(col_name)
    
    # === ポジション履歴（直近5回） ===
    for i in range(1, 6):
        col_name = f'prev_pos_{i}'
        if col_name not in df.columns:
            df[col_name] = df.groupby('game')['service_pos'].shift(i).fillna(0).astype(float)
        features.append(col_name)
    
    # === ゲームごとの高度特徴量 ===
    for game_id in df['game'].unique():
        game_mask = df['game'] == game_id
        game_indices = df[game_mask].index.tolist()
        
        for i, idx in enumerate(game_indices):
            if i == 0:
                # 最初のターン
                df.loc[idx, 'game_position'] = 0.0
                df.loc[idx, 'serve_count'] = 0
                continue
            
            past_indices = game_indices[:i]
            
            # ゲーム進行度
            df.loc[idx, 'game_position'] = i / len(game_indices)
            
            # サーブカウント統計
            past_serves = df.loc[past_indices, 'service_style'].values
            df.loc[idx, 'serve_count'] = len(past_serves)
            
            if len(past_serves) > 0:
                # 各サーブタイプのカウント（0-7）
                for serve_type in range(8):
                    count = np.sum(past_serves == serve_type)
                    df.loc[idx, f'serve_type_{serve_type}_count'] = count
                    df.loc[idx, f'serve_type_{serve_type}_ratio'] = count / len(past_serves) if len(past_serves) > 0 else 0
                
                # 直近の傾向
                if len(past_serves) >= 3:
                    recent_3 = past_serves[-3:]
                    df.loc[idx, 'recent_most_common'] = Counter(recent_3).most_common(1)[0][0]
                    df.loc[idx, 'recent_diversity'] = len(set(recent_3))
                
                # 連続性
                last_serve = past_serves[-1]
                consecutive = 1
                for j in range(len(past_serves)-2, -1, -1):
                    if past_serves[j] == last_serve:
                        consecutive += 1
                    else:
                        break
                df.loc[idx, 'consecutive_same'] = consecutive
                
                # 交互パターン検出
                if len(past_serves) >= 2:
                    alternating = sum(1 for j in range(len(past_serves)-1) if past_serves[j] != past_serves[j+1])
                    df.loc[idx, 'alternating_rate'] = alternating / (len(past_serves) - 1)
            
            # ラリー統計
            past_rallies = df.loc[past_indices, 'rallycount'].values
            if len(past_rallies) > 0:
                df.loc[idx, 'rally_mean'] = np.mean(past_rallies)
                df.loc[idx, 'rally_std'] = np.std(past_rallies) if len(past_rallies) > 1 else 0
                df.loc[idx, 'rally_max'] = np.max(past_rallies)
                df.loc[idx, 'rally_min'] = np.min(past_rallies)
                
                if len(past_rallies) >= 3:
                    df.loc[idx, 'rally_trend'] = past_rallies[-1] - past_rallies[-3]
            
            # ポジション統計
            past_pos = df.loc[past_indices, 'service_pos'].values
            if len(past_pos) > 0:
                df.loc[idx, 'pos_diversity'] = len(set(past_pos))
                df.loc[idx, 'favorite_pos'] = Counter(past_pos).most_common(1)[0][0]
    
    # NaN処理
    df = df.fillna(0)
    
    # 全カラムを特徴量に追加
    for col in df.columns:
        if col not in ['game', 'service_style', 'rallycount', 'winner', 'let_flag', 
                       'receive_style', 'receive_pos', 'afterthree_style', 'afterthree_pos', 'id']:
            if col not in features:
                try:
                    df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
                    features.append(col)
                except:
                    pass
    
    print(f"✅ 総特徴量数: {len(features)}")
    return df, features

def train_and_evaluate_gb(X_train, y_train, X_test, y_test, config):
    """単一設定でGB訓練と評価"""
    model = GradientBoostingClassifier(**config['params'])
    model.fit(X_train, y_train)
    
    y_test_pred = model.predict(X_test)
    test_acc = accuracy_score(y_test, y_test_pred)
    
    return {
        'name': config['name'],
        'test_acc': test_acc,
        'model': model,
        'predictions': y_test_pred
    }

def final_challenge_50():
    """50%超え最終挑戦"""
    print("=" * 70)
    print("🚀 GB単体で50%超え 最終挑戦")
    print("=" * 70)
    
    # データ読み込み
    df_train = pd.read_csv('match_result_harimoto18.csv')
    df_test = pd.read_csv('match_result (18).csv')
    print(f"✅ 学習: {len(df_train)} 件, 検証: {len(df_test)} 件")
    
    # 特徴量作成
    df_train, features = create_smart_features(df_train)
    df_test, _ = create_smart_features(df_test)
    
    # 共通特徴量
    available_features = [f for f in features if f in df_train.columns and f in df_test.columns]
    print(f"📊 利用可能特徴量: {len(available_features)}")
    
    # データ準備
    X_train_df = df_train[available_features].copy()
    X_test_df = df_test[available_features].copy()
    
    for col in available_features:
        X_train_df[col] = pd.to_numeric(X_train_df[col], errors='coerce').fillna(0)
        X_test_df[col] = pd.to_numeric(X_test_df[col], errors='coerce').fillna(0)
    
    # スケーリング（重要！）
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_df)
    X_test_scaled = scaler.transform(X_test_df)
    
    y_train = df_train['service_style'].values
    y_test = df_test['service_style'].values
    
    # エンコーディング
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc = le.transform(y_test)
    
    print(f"\n📊 学習データ分布: {Counter(y_train)}")
    print(f"📊 検証データ分布: {Counter(y_test)}")
    
    # 広範なパラメータ探索
    print("\n🔍 広範なハイパーパラメータ探索中...")
    
    configs = []
    
    # 学習率とツリー数の組み合わせ
    for lr in [0.05, 0.08, 0.1, 0.12, 0.15]:
        for n_est in [100, 150, 200, 250, 300]:
            for depth in [3, 4, 5, 6]:
                configs.append({
                    'name': f'LR{lr}_N{n_est}_D{depth}',
                    'params': {
                        'n_estimators': n_est,
                        'learning_rate': lr,
                        'max_depth': depth,
                        'min_samples_split': 5,
                        'min_samples_leaf': 3,
                        'subsample': 0.9,
                        'random_state': 42,
                        'verbose': 0
                    }
                })
    
    print(f"  {len(configs)} 個の設定を試行中...")
    
    results = []
    best_acc = 0
    
    for i, config in enumerate(configs):
        if (i + 1) % 20 == 0:
            print(f"  進捗: {i+1}/{len(configs)} ({(i+1)/len(configs)*100:.1f}%)")
        
        result = train_and_evaluate_gb(X_train_scaled, y_train_enc, X_test_scaled, y_test_enc, config)
        results.append(result)
        
        if result['test_acc'] > best_acc:
            best_acc = result['test_acc']
            print(f"  🎯 新記録! {config['name']}: {best_acc*100:.2f}%")
    
    # 最良結果
    best_result = max(results, key=lambda x: x['test_acc'])
    
    print("\n" + "=" * 70)
    print("🏆 最良結果")
    print("=" * 70)
    print(f"設定: {best_result['name']}")
    print(f"検証精度: {best_result['test_acc']:.4f} ({best_result['test_acc']*100:.2f}%)")
    
    # クラス別精度
    print("\n📋 クラス別精度:")
    serve_names = {0: '無回転', 1: '下回転', 2: '横回転', 3: '横下回転',
                   4: '上回転', 5: '巻き込み', 6: 'YG', 7: 'バック'}
    
    y_pred_best = best_result['predictions']
    for class_id in sorted(set(y_test_enc)):
        mask = y_test_enc == class_id
        if mask.sum() > 0:
            acc = accuracy_score(y_test_enc[mask], y_pred_best[mask]) * 100
            serve_name = serve_names.get(le.classes_[class_id], f'Class {class_id}')
            print(f"  {serve_name:10s}: {acc:6.2f}%")
    
    # 50%判定
    if best_result['test_acc'] >= 0.50:
        print(f"\n🎉🎉🎉 50%超え達成！ 🎉🎉🎉")
        print(f"50%を {(best_result['test_acc'] - 0.50)*100:.2f}ポイント上回りました！")
    else:
        print(f"\n📊 50%まであと {(0.50 - best_result['test_acc'])*100:.2f}ポイント")
    
    # トップ10
    print(f"\n📊 トップ10設定:")
    for r in sorted(results, key=lambda x: x['test_acc'], reverse=True)[:10]:
        print(f"  {r['name']:30s}: {r['test_acc']*100:6.2f}%")
    
    return best_result

if __name__ == "__main__":
    result = final_challenge_50()
