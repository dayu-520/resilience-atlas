import { renderToStaticMarkup } from 'react-dom/server'
import { expect, it } from 'vitest'
import { CitationCardDeck } from './CitationCardDeck'
import { EvidenceTableAnchor, LiteratureExcerpt } from './LiteratureExcerpt'

const table = '对象 | 数值\n--- | ---:\n南区 \\| 近场 | <示例> [7]'

it('原文保留说明、转义管线和原始引用编号', () => {
  const html = renderToStaticMarkup(<LiteratureExcerpt text={`表 2 示意\n${table}\n\n说明仍然保留。`} />)
  expect(html).toContain('<p>表 2 示意</p>')
  expect(html).toContain('<td>南区 | 近场</td>')
  expect(html).toContain('<td data-align="right">&lt;示例&gt; [7]</td>')
  expect(html).toContain('说明仍然保留。')
  expect(html).not.toContain('inline-cite')
})

it('可识别完整压缩表格，缺失的单元格保留为原始片段', () => {
  const compact = '| 区域 | 数值 | | --- | --- | | 南区 | 50 米 |'
  expect(renderToStaticMarkup(<LiteratureExcerpt text={compact} />)).toContain('<td>50 米</td>')
  expect(renderToStaticMarkup(<LiteratureExcerpt text="普通文本 A | B" />)).toBe('<p>普通文本 A | B</p>')
  const html = renderToStaticMarkup(<LiteratureExcerpt text={`${table}\n| 截断的行`} />)
  expect(html).toContain('<p>| 截断的行</p>')
  expect(html).not.toContain('<td>截断的行</td>')
})

it('证据明确标注表、行、列和摘录并保留摘录表格', () => {
  const html = renderToStaticMarkup(<EvidenceTableAnchor evidence={{
    id: 'e', citation_index: 1, document_id: 'doc', document_version: 'v1',
    document_title: '设计要求', chunk_id: 'c', table: '表 2', row: '南区', column: '数值', quote: table,
  }} />)
  expect(html).toContain('<dt>表格</dt><dd>表 2</dd>')
  expect(html).toContain('<dt>行</dt><dd>南区</dd>')
  expect(html).toContain('<dt>列</dt><dd>数值</dd>')
  expect(html).toContain('<dt>摘录</dt>')
  expect(html).toContain('<table class="markdown-table">')
})

it('溯源对照阅读器渲染选中引文和上下文表格', () => {
  const html = renderToStaticMarkup(<CitationCardDeck
    citations={[{
      chunk_id: 'c', document_id: 'doc', document_title: '设计要求', score: 1,
      snippet: table, parent_context: `前文\n${table}`,
    }]}
    activeIndex={0}
    onSelect={() => {}}
    onOpen={() => {}}
    onDownload={() => {}}
    showInlineReader
  />)
  expect(html).toContain('class="cite-3d-snippet">对象 · 数值</p>')
  expect(html.match(/<table class="markdown-table">/g)).toHaveLength(2)
  expect(html).toContain('全屏查看完整文献')
  expect(html).toContain('展开所在章节完整上下文')
})

it('命中证据单元格时在原文表格中高亮对应格', () => {
  const html = renderToStaticMarkup(<CitationCardDeck
    citations={[{
      chunk_id: 'c', document_id: 'doc', document_title: '广州指引', page_number: 11, score: 1,
      snippet: '表4.1\n| 指标 | 起降点 | 起降基地 |\n| --- | --- | --- |\n| 起降位数目 | 1 | ≥4 |',
    }]}
    evidence={[{
      id: 'e1', citation_index: 1, document_id: 'doc', document_version: 'v2',
      document_title: '广州指引', chunk_id: 'c', page: 11,
      table: '表4.1', row: '起降位数目', column: '起降基地', quote: '≥4',
    }]}
    activeIndex={0}
    onSelect={() => {}}
    onOpen={() => {}}
    onDownload={() => {}}
    showInlineReader
  />)
  expect(html).toContain('data-highlighted="true" class="is-highlighted-cell">≥4</td>')
  expect(html).not.toContain('is-highlighted-cell">1</td>')
})
