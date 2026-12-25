import Markdown from 'react-markdown'
import remarkGfm from 'remark-gfm'

// Shows one assistant answer: the text (the model writes Markdown: **bold**, lists, code blocks)
// with small numbered badges where the model cited a source, and a "Sources" list underneath.

// The model writes citations as [1] or as the full-width 【1】. Both are recognised.
const MARKER_ALL = /[[\u3010]\d+[\]\u3011]/g
const UNFINISHED_MARKER_AT_END = /[[\u3010]\d*$/

function isWebAddress(source) {
  return /^https?:\/\//i.test(source)
}

// The backend numbers citations by search result (e.g. 3 and 7). People expect 1, 2, 3 in the order
// they appear, and one line per place, so several results from the same page share one number.
function groupCitations(citations) {
  const groups = []
  const numberFor = {}
  for (const citation of citations) {
    const key = `${citation.source}|${citation.page ?? ''}`
    let index = groups.findIndex((group) => group.key === key)
    if (index === -1) {
      groups.push({ key, source: citation.source, page: citation.page })
      index = groups.length - 1
    }
    numberFor[citation.n] = index + 1
  }
  return { groups, numberFor }
}

function describe(group) {
  return group.page == null ? group.source : `${group.source}, page ${group.page}`
}

function Badge({ number, group }) {
  if (isWebAddress(group.source)) {
    // Only real web addresses become links; rel="noreferrer noopener" keeps the other site from reaching this page.
    return (
      <a className="cite" href={group.source} target="_blank" rel="noreferrer noopener" title={describe(group)}>
        {number}
      </a>
    )
  }
  return <span className="cite" title={describe(group)}>{number}</span>
}

// Replaces every citation marker with a Markdown link "[2](#cite-2)" holding the number shown to
// the reader; the "a" renderer below turns those links into badges. Markers that point to nothing
// real are dropped.
function markersToLinks(text, numberFor) {
  return text.replace(MARKER_ALL, (marker) => {
    const number = numberFor[Number(marker.replace(/\D/g, ''))]
    return number ? `[${number}](#cite-${number})` : ''
  })
}

function Answer({ message }) {
  const { groups, numberFor } = groupCitations(message.citations || [])

  // While the answer is still being written we do not know the sources yet,
  // so the raw markers are hidden until it is complete.
  const text = message.pending
    ? message.text.replace(MARKER_ALL, '').replace(UNFINISHED_MARKER_AT_END, '')
    : markersToLinks(message.text, numberFor)

  const components = {
    a({ href, children }) {
      if (href && href.startsWith('#cite-')) {
        const number = Number(href.slice('#cite-'.length))
        return groups[number - 1] ? <Badge number={number} group={groups[number - 1]} /> : null
      }
      // Links the model writes itself open in a new tab.
      return <a href={href} target="_blank" rel="noreferrer noopener">{children}</a>
    },
  }

  return (
    <>
      <div className="markdown">
        <Markdown remarkPlugins={[remarkGfm]} components={components}>{text}</Markdown>
      </div>

      {groups.length > 0 && (
        <div className="sources">
          <div className="sources-title">Sources</div>
          <ul>
            {groups.map((group, index) => (
              <li key={group.key}>
                <Badge number={index + 1} group={group} />
                {isWebAddress(group.source) ? (
                  <a className="source-name" href={group.source} target="_blank" rel="noreferrer noopener" title={group.source}>
                    {group.source}
                  </a>
                ) : (
                  <span className="source-name" title={group.source}>{group.source}</span>
                )}
                {group.page != null && <span className="source-page">page {group.page}</span>}
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  )
}

export default Answer
