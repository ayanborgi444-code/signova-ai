/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import { useCallback, useEffect, useState } from 'react';
import { onAuthStateChanged, type User } from 'firebase/auth';
import { Cloud, CloudUpload, LogIn, LogOut, RefreshCw } from 'lucide-react';
import { auth, signInWithGoogle, signOutUser } from './firebase';
import { WorkspaceLayout } from './layouts/WorkspaceLayout';
import { ConversationModePage } from './pages/ConversationModePage';
import { DatasetManagerPage } from './pages/DatasetManagerPage';
import { GestureLibraryPage } from './pages/GestureLibraryPage';
import { ModelAnalyticsPage } from './pages/ModelAnalyticsPage';
import { ModelTrainingPage } from './pages/ModelTrainingPage';
import { api } from './services/api';
import {
  hydrateBackendFromCloud,
  pushAllLocalToCloud,
} from './services/cloudSync';
import type {
  ModelStatusResponse,
  NavPageId,
} from './types/signova';

export default function App() {
  const [activePage, setActivePage] = useState<NavPageId>('conversation');
  const [modelStatus, setModelStatus] = useState<ModelStatusResponse | null>(null);
  const [settings, setSettings] = useState<Record<string, string>>({});
  const [user, setUser] = useState<User | null>(null);
  const [isSyncing, setIsSyncing] = useState(false);
  const [syncMessage, setSyncMessage] = useState<string | null>(null);
  const [orphanedModelVersion, setOrphanedModelVersion] = useState<string | null>(null);

  const pushNotification = useCallback(
    (_title: string, _detail: string, _level: 'info' | 'success' | 'warning' | 'error' = 'info') => {
      // Notifications handled inline within active pages
    },
    []
  );

  const refreshCoreState = useCallback(async () => {
    try {
      const [mRes, sRes] = await Promise.all([
        api.modelStatus(),
        api.getSettings(),
      ]);
      setModelStatus(mRes);
      setSettings(sRes.settings);
    } catch {
      // Backend connection retry happens on next user action
    }
  }, []);

  const runCloudHydrate = useCallback(async () => {
    setIsSyncing(true);
    try {
      const summary = await hydrateBackendFromCloud();
      setOrphanedModelVersion(summary.orphanedModelVersion);
      if (summary.samplesCount > 0 || summary.modelsCount > 0) {
        setSyncMessage(`Loaded ${summary.samplesCount} samples`);
      } else {
        setSyncMessage(null);
      }
      await refreshCoreState();
    } catch (err) {
      console.error('Cloud hydrate failed:', err);
      await refreshCoreState();
    } finally {
      setIsSyncing(false);
    }
  }, [refreshCoreState]);

  useEffect(() => {
    void runCloudHydrate();
  }, [runCloudHydrate]);

  useEffect(() => {
    const unsubscribe = onAuthStateChanged(auth, (nextUser) => {
      setUser(nextUser);
    });
    return unsubscribe;
  }, []);

  const handleSignIn = async () => {
    setSyncMessage(null);
    try {
      await signInWithGoogle();
      await runCloudHydrate();
    } catch (err) {
      setSyncMessage(err instanceof Error ? err.message : 'Sign-in cancelled');
    }
  };

  const handleSaveAllToCloud = async () => {
    if (!user) {
      await handleSignIn();
      return;
    }
    setIsSyncing(true);
    setSyncMessage(null);
    try {
      const res = await pushAllLocalToCloud();
      setOrphanedModelVersion(null);
      setSyncMessage(`Saved ${res.samplesSaved} samples, ${res.modelsSaved} model`);
      await refreshCoreState();
    } catch (err) {
      setSyncMessage(err instanceof Error ? err.message : 'Save failed');
    } finally {
      setIsSyncing(false);
    }
  };

  const handleSignOut = async () => {
    await signOutUser();
    setSyncMessage(null);
  };

  const threshold = Number(settings.confidence_threshold || 0.65);
  const smoothing = Number(settings.smoothing_window || 5);
  const consistency = Number(settings.temporal_consistency || 3);

  const sidebarFooter = (
    <div className="bg-white border border-[#E4E1F4] rounded-xl p-2.5 space-y-2">
      <div className="flex items-center justify-between gap-2">
        <div className="flex items-center gap-1.5 min-w-0">
          <Cloud className={`w-3.5 h-3.5 shrink-0 ${user ? 'text-[#65B89A]' : 'text-[#8B7CF6]'}`} />
          <span className="text-[11px] font-medium text-[#29263A] truncate">
            {user ? user.displayName?.split(' ')[0] || 'Saved Cloud' : 'Cloud Storage'}
          </span>
        </div>
        {user && (
          <button
            type="button"
            onClick={handleSignOut}
            title="Sign out"
            className="p-1 text-[#77748A] hover:text-[#29263A] rounded-md"
          >
            <LogOut className="w-3 h-3" />
          </button>
        )}
      </div>

      {user ? (
        <button
          type="button"
          onClick={handleSaveAllToCloud}
          disabled={isSyncing}
          className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#8B7CF6] hover:bg-[#7A6AE8] disabled:opacity-60 text-white text-[11px] font-medium transition-colors"
        >
          {isSyncing ? (
            <RefreshCw className="w-3 h-3 animate-spin" />
          ) : (
            <CloudUpload className="w-3 h-3" />
          )}
          <span>
            {isSyncing
              ? 'Syncing...'
              : orphanedModelVersion
              ? `Save ${orphanedModelVersion.split('-')[0]}`
              : 'Save All to Cloud'}
          </span>
        </button>
      ) : (
        <button
          type="button"
          onClick={handleSignIn}
          className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-[#F1F0FA] hover:bg-[#E4E1F4] text-[#29263A] text-[11px] font-medium transition-colors"
        >
          <LogIn className="w-3 h-3 text-[#8B7CF6]" />
          <span>Sign in to Save</span>
        </button>
      )}

      {syncMessage && (
        <p className="text-[10px] text-[#77748A] leading-tight truncate" title={syncMessage}>
          {syncMessage}
        </p>
      )}
    </div>
  );

  return (
    <WorkspaceLayout activePage={activePage} onNavigate={setActivePage} sidebarFooter={sidebarFooter}>
      {activePage === 'conversation' && (
        <ConversationModePage
          modelStatus={modelStatus}
          onNavigate={setActivePage}
          onRefreshState={refreshCoreState}
          onNotify={pushNotification}
          defaultThreshold={threshold}
          defaultSmoothing={smoothing}
          defaultConsistency={consistency}
        />
      )}

      {activePage === 'training' && (
        <ModelTrainingPage
          onTrainingFinished={refreshCoreState}
          onNotify={pushNotification}
          onNavigate={setActivePage}
        />
      )}

      {activePage === 'dataset' && (
        <DatasetManagerPage
          onNotify={pushNotification}
          onDatasetChanged={refreshCoreState}
          onNavigate={setActivePage}
        />
      )}

      {activePage === 'library' && (
        <GestureLibraryPage
          onNotify={pushNotification}
          onNavigate={setActivePage}
          onDataChanged={refreshCoreState}
        />
      )}

      {activePage === 'analytics' && <ModelAnalyticsPage onNavigate={setActivePage} />}
    </WorkspaceLayout>
  );
}
