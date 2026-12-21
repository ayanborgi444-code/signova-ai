import React from 'react';
import { AlertTriangle, RefreshCw } from 'lucide-react';

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

export class ErrorBoundary extends React.Component<
  { children: React.ReactNode },
  ErrorBoundaryState
> {
  constructor(props: { children: React.ReactNode }) {
    super(props);
    this.state = { hasError: false, message: '' };
  }

  static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    let message = 'Something went wrong while rendering the workspace.';
    try {
      const parsed = JSON.parse(error.message) as { error?: string; operationType?: string };
      if (parsed && typeof parsed.error === 'string') {
        if (parsed.error.toLowerCase().includes('permission')) {
          message = 'Cloud sync permission denied. Sign in with your verified Google account to save or edit shared data.';
        } else {
          message = parsed.error;
        }
      }
    } catch {
      if (error.message) message = error.message;
    }
    return { hasError: true, message };
  }

  componentDidCatch(error: Error) {
    console.error('UI ErrorBoundary caught:', error.message);
  }

  render() {
    if (this.state.hasError) {
      return (
        <div className="min-h-screen bg-[#FAFAFF] flex items-center justify-center p-6">
          <div className="max-w-md w-full bg-white border border-[#E6E4F2] rounded-2xl p-6 text-center space-y-4 shadow-sm">
            <div className="w-11 h-11 rounded-xl bg-amber-50 text-amber-600 flex items-center justify-center mx-auto">
              <AlertTriangle className="w-5 h-5" />
            </div>
            <div className="space-y-1">
              <h2 className="font-display font-semibold text-[#29263A] text-base">
                Unable to load this view
              </h2>
              <p className="text-xs text-[#77748A] leading-relaxed">{this.state.message}</p>
            </div>
            <button
              type="button"
              onClick={() => window.location.reload()}
              className="inline-flex items-center gap-2 px-4 py-2 rounded-xl bg-[#8B7CF6] text-white text-xs font-medium hover:bg-[#7A6AE8]"
            >
              <RefreshCw className="w-3.5 h-3.5" />
              Reload app
            </button>
          </div>
        </div>
      );
    }

    return this.props.children;
  }
}
