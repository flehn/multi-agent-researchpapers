import { useCallback, useEffect, useMemo, useState } from "react";
import {
  addProjectChat,
  createProject,
  deleteProject,
  listProjects,
  Project,
  renameProject,
  setInProject,
} from "./api";

export interface Projects {
  /** Newest first; null until they are loaded. */
  list: Project[] | null;
  error: string | null;
  refresh: () => Promise<void>;
  create: (name: string) => Promise<Project>;
  rename: (projectId: string, name: string) => Promise<void>;
  remove: (projectId: string) => Promise<void>;
  setPaper: (projectId: string, paperId: string, included: boolean) => Promise<void>;
  addChat: (projectId: string, sessionId: string) => Promise<void>;
}

/** The signed-in user's projects, shared by "My papers" and the chat. */
export function useProjects(accessToken: string | null): Projects {
  const [list, setList] = useState<Project[] | null>(null);
  const [error, setError] = useState<string | null>(null);
  const signedIn = accessToken !== null;

  const refresh = useCallback(async () => {
    try {
      setList(await listProjects(accessToken));
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Your projects could not be loaded.");
    }
  }, [accessToken]);

  // A refreshed token belongs to the same user, so only signing in or out reloads.
  useEffect(() => {
    setList(null);
    setError(null);
    if (signedIn) void refresh();
  }, [signedIn]);

  return useMemo(() => {
    const replace = (project: Project) =>
      setList((prev) =>
        (prev ?? []).map((p) => (p.project_id === project.project_id ? project : p))
      );
    return {
      list,
      error,
      refresh,
      create: async (name) => {
        const project = await createProject(name, accessToken);
        setList((prev) => [project, ...(prev ?? [])]);
        return project;
      },
      rename: async (projectId, name) =>
        replace(await renameProject(projectId, name, accessToken)),
      remove: async (projectId) => {
        await deleteProject(projectId, accessToken);
        setList((prev) => (prev ?? []).filter((p) => p.project_id !== projectId));
      },
      setPaper: async (projectId, paperId, included) =>
        replace(await setInProject(projectId, paperId, included, accessToken)),
      addChat: async (projectId, sessionId) =>
        replace(await addProjectChat(projectId, sessionId, accessToken)),
    };
  }, [list, error, refresh, accessToken]);
}
