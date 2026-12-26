import { lazy, Suspense } from 'solid-js';
import { render } from 'solid-js/web';
import './ui/styles.css';
import App from './App';

const ArchVisualizerApp = lazy(() => import('./arch/ArchVisualizerApp'));

const root = document.getElementById('root');
if (root) {
  const path = window.location.pathname;
  const isArch = path === '/arch' || path === '/arch/' || path.startsWith('/arch/');
  render(
    () =>
      isArch ? (
        <Suspense fallback={<div style={{ color: '#94a3b8', padding: '24px' }}>Loading 3D WebGPU visualizer…</div>}>
          <ArchVisualizerApp />
        </Suspense>
      ) : (
        <App />
      ),
    root,
  );
}
