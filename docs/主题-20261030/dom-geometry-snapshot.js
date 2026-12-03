/* Read-only DOM expression. Run with the authorized visible browser tab's DOM
 * evaluator. Use the same project, viewport, zoom, selection, scroll and paused
 * replay position for each theme. This file does not switch a theme or call APIs. */
(() => {
  const round = value => Math.round(value * 1000) / 1000;
  const properties = ['display', 'position', 'boxSizing', 'width', 'height', 'minWidth', 'maxWidth', 'minHeight', 'maxHeight', 'padding', 'margin', 'gap', 'rowGap', 'columnGap', 'borderTopWidth', 'borderRightWidth', 'borderBottomWidth', 'borderLeftWidth', 'borderRadius', 'outlineWidth', 'outlineOffset', 'fontFamily', 'fontSize', 'fontWeight', 'lineHeight', 'letterSpacing', 'gridTemplateColumns', 'gridTemplateRows', 'flex', 'flexDirection', 'alignItems', 'justifyContent', 'transform', 'overflow'];
  const selectors = ['.home-header', '.brand', '.brand-mark', '.home-main', '.home-hero', '.home-actions', '.projects-section', '.project-card', '.game-workspace', '.game-topbar', '.game-project', '.game-topbar>button', '.game-body', '.canvas', '.react-flow__viewport', '.game-library', '.game-start', '.run-secondary', '.module-search', '.game-module-list', '.module-choice', '.game-library-tabs', '.library-actions', '.game-bottom-bar', '.game-bottom-bar>button', '.game-bottom-bar>select', '.animation-progress', '.react-flow__node', '.module-tile', '.tile-title', '.tile-core', '.tile-port', '.tile-port>span', '.react-flow__handle', '.tile-gauge', '.tile-stream', '.tile-topology', '.tile-output-results', '.react-flow__controls', '.modal', '.modal>header', '.modal>footer', '.inspector-content', '.form-grid', '.appearance-settings', '.trace-panel', '.classification-results', '.classification-controls', '.classification-summary', '.classification-sample', '.pixel-grid'];
  const elements = selectors.flatMap(selector => Array.from(document.querySelectorAll(selector)).map((element, index) => {
    const rect = element.getBoundingClientRect(), style = getComputedStyle(element);
    const geometry = Object.fromEntries(properties.map(key => [key, style[key]]));
    if (element.matches('.game-body>.canvas')) for (const key of ['backgroundSize','backgroundPosition','backgroundRepeat']) geometry[key]=style[key];
    return {key: selector + ':' + index, nodeId: element.getAttribute('data-id'), port: element.getAttribute('data-handleid'), rect: [rect.x, rect.y, rect.width, rect.height].map(round), scroll: [element.scrollLeft, element.scrollTop, element.scrollWidth, element.scrollHeight], geometry};
  }));
  const edgePaths = Array.from(document.querySelectorAll('.react-flow__edge-path')).map(element => ({id: element.id, d: element.getAttribute('d'), strokeWidth: getComputedStyle(element).strokeWidth}));
  const dataPixels = Array.from(document.querySelectorAll('.pixel-grid i,.flow-individual svg rect')).map(element => {
    const style = getComputedStyle(element);
    const effects = [];
    for (let current = element; current; current = current.parentElement) {
      const css = getComputedStyle(current);
      if (css.filter !== 'none' || css.opacity !== '1' || css.mixBlendMode !== 'normal') effects.push({tag:current.tagName, class:current.getAttribute('class'), filter:css.filter, opacity:css.opacity, mixBlendMode:css.mixBlendMode});
    }
    return {inline: element.getAttribute('style'), fill: style.fill, background: style.backgroundColor, effects};
  });
  const controls = Array.from(document.querySelectorAll('input,select,textarea')).filter(element => element.getAttribute('aria-label') !== '应用主题').map((element, index) => ({index, label:element.getAttribute('aria-label'), type:element.type, value:element.value, checked:element.checked, disabled:element.disabled}));
  const semantic = Array.from(document.querySelectorAll('.game-start,.module-tile.invalid,.module-tile.active,.classification-sample.correct,.classification-sample.incorrect,.classification-sample.unknown,.form-error')).map(element => {const style=getComputedStyle(element);return {class:element.getAttribute('class'), color:style.color, background:style.backgroundColor, outline:style.outlineColor};});
  return {theme:document.documentElement.dataset.theme || 'original', viewport:[innerWidth,innerHeight,devicePixelRatio], title:document.title, elements, edgePaths, dataPixels, controls, semantic};
})()
