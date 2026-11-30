import type { DaemonClient } from '../client/http.js'
import type { MessageAttachment } from '../tui/types.js'
import { prepareAttachmentUploads } from '../tui/utils/attachments.js'

export interface PendingAttachmentInput {
  path: string
}

export async function uploadAttachments(
  httpClient: Pick<DaemonClient, 'uploadFiles'>,
  attachments: PendingAttachmentInput[],
): Promise<{
  fileIds: string[]
  messageAttachments: MessageAttachment[]
  notices: string[]
}> {
  const prepared = await prepareAttachmentUploads(
    Array.from(new Map(attachments.map((attachment) => [attachment.path, attachment])).values()),
  )

  const uploaded = await httpClient.uploadFiles(
    prepared.uploads.map((file) => ({
      filename: file.filename,
      content: file.content,
    })),
  )

  return {
    fileIds: uploaded.files.map((file) => file.id),
    messageAttachments: prepared.uploads.map((file, index) => ({
      id: uploaded.files[index]?.id,
      path: file.path,
      filename: file.filename,
    })),
    notices: prepared.notices,
  }
}
