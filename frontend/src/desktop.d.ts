export {};
declare global {
  interface Window {
    neuralDesktop?: {
      currentTheme?(): Promise<'original'|'nightlords'|'thousandsons'>;
      setTheme?(theme:'original'|'nightlords'|'thousandsons'): Promise<'original'|'nightlords'|'thousandsons'>;
      onThemeChanged?(callback:(theme:'original'|'nightlords'|'thousandsons')=>void):()=>void;
      onPrepareClose(callback: () => Promise<{ok:boolean;error?:string}>): () => void;
      onCloseCancelled(callback: () => void): () => void;
      onBackendReady(callback: (value:{origin:string}) => void): () => void;
      currentBackend(): Promise<{origin:string|null}>;
      openLogs(): Promise<void>;
      openData(): Promise<void>;
      retry(): Promise<void>;
    };
  }
}
