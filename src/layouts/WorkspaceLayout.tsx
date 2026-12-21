import React, { useState } from 'react';
import {
  BarChart3,
  BookOpen,
  Cpu,
  Database,
  Menu,
  MessageSquare,
  X,
} from 'lucide-react';
import type { NavPageId } from '../types/signova';

interface WorkspaceLayoutProps {
  activePage: NavPageId;
  onNavigate: (page: NavPageId) => void;
  sidebarFooter?: React.ReactNode;
  children: React.ReactNode;
}

const NAV_ITEMS: Array<{ id: NavPageId; label: string; icon: React.ComponentType<{ className?: string }> }> = [
  { id: 'conversation', label: 'Conversation Mode', icon: MessageSquare },
  { id: 'training', label: 'Model Training', icon: Cpu },
  { id: 'dataset', label: 'Dataset Manager', icon: Database },
  { id: 'library', label: 'Gesture Library', icon: BookOpen },
  { id: 'analytics', label: 'Model Analytics', icon: BarChart3 },
];

export const WorkspaceLayout: React.FC<WorkspaceLayoutProps> = ({
  activePage,
  onNavigate,
  sidebarFooter,
  children,
}) => {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  return (
    <div className="min-h-screen bg-[#FAFAFF] text-[#29263A] flex">
      {/* Mobile Backdrop */}
      {mobileMenuOpen && (
        <div
          className="fixed inset-0 z-30 bg-[#29263A]/20 backdrop-blur-[1px] lg:hidden"
          onClick={() => setMobileMenuOpen(false)}
        />
      )}

      {/* Sidebar */}
      <aside
        className={`fixed inset-y-0 left-0 z-40 w-[212px] bg-[#F1F0FA] border-r border-[#E4E1F4] flex flex-col transition-transform duration-200 lg:static lg:translate-x-0 ${
          mobileMenuOpen ? 'translate-x-0' : '-translate-x-full'
        }`}
      >
        <div className="h-12 px-5 flex items-center justify-between border-b border-[#E4E1F4]">
          <button
            type="button"
            onClick={() => onNavigate('conversation')}
            className="flex items-center gap-2.5 text-left focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#8B7CF6] rounded-lg"
          >
            <svg width="26" height="26" viewBox="0 0 32 32" fill="none" aria-hidden="true">
              <rect width="32" height="32" rx="9" fill="#8B7CF6" />
              <path
                d="M11 19.5V12.5C11 11.67 11.67 11 12.5 11C13.33 11 14 11.67 14 12.5V16.5M14 15.5V10.5C14 9.67 14.67 9 15.5 9C16.33 9 17 9.67 17 10.5V16.5M17 15.5V11.5C17 10.67 17.67 10 18.5 10C19.33 10 20 10.67 20 11.5V17.5C20 20.81 17.54 23.5 14.5 23.5C12.2 23.5 10.4 22.1 9.5 20.1"
                stroke="#FFFFFF"
                strokeWidth="1.9"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
              <circle cx="22.5" cy="9.5" r="2.2" fill="#E8B8D8" />
            </svg>
            <span className="font-display font-bold text-[16px] tracking-tight text-[#29263A] whitespace-nowrap">
              SIGNOVA AI
            </span>
          </button>

          <button
            type="button"
            onClick={() => setMobileMenuOpen(false)}
            className="lg:hidden p-1.5 text-[#77748A] hover:text-[#29263A]"
            aria-label="Close navigation menu"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1 overflow-y-auto" aria-label="Primary Navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activePage === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onNavigate(item.id);
                  setMobileMenuOpen(false);
                }}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-xl text-[14px] font-medium transition-colors whitespace-nowrap focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#8B7CF6] ${
                  isActive
                    ? 'bg-white text-[#29263A] shadow-[0_1px_3px_rgba(41,38,58,0.06)] border border-[#E4E1F4]'
                    : 'text-[#77748A] hover:text-[#29263A] hover:bg-white/60'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${isActive ? 'text-[#8B7CF6]' : 'text-[#77748A]'}`} />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        {sidebarFooter && (
          <div className="p-3 border-t border-[#E4E1F4]">{sidebarFooter}</div>
        )}
      </aside>

      {/* Main Content Shell */}
      <div className="flex-1 flex flex-col min-w-0">
        {/* Clean Minimal Top Bar */}
        <header className="h-12 bg-white/95 backdrop-blur-sm border-b border-[#E6E4F2] px-4 sm:px-6 flex items-center gap-3 sticky top-0 z-20">
          <button
            type="button"
            onClick={() => setMobileMenuOpen(true)}
            className="lg:hidden p-1.5 -ml-1 rounded-lg text-[#77748A] hover:text-[#29263A] hover:bg-[#F1F0FA]"
            aria-label="Open menu"
          >
            <Menu className="w-5 h-5" />
          </button>
          <span className="font-display font-bold text-[#29263A] text-base tracking-tight whitespace-nowrap">
            SIGNOVA AI
          </span>
        </header>

        {/* Main Viewport */}
        <main className="flex-1 p-3 sm:p-4 max-w-[1320px] w-full mx-auto flex flex-col">
          {children}
        </main>
      </div>
    </div>
  );
};
