import random
import os
import shutil
import argparse
from PIL import Image, ImageDraw, ImageStat, ImageFile

# Permite carregar imagens possivelmente truncadas/estranhas
ImageFile.LOAD_TRUNCATED_IMAGES = True

# OpenSlide (opcional) para TIFFs gigantes (WSI)
try:
    import openslide  # type: ignore
    HAS_OPENSLIDE = True
except Exception:
    HAS_OPENSLIDE = False

# tifffile (opcional) para BigTIFF/WSI sem OpenSlide
try:
    import tifffile  # type: ignore
    import numpy as np  # type: ignore
    HAS_TIFFFILE = True
except Exception:
    HAS_TIFFFILE = False

# ===================================================================
# SEÇÃO 1: Simulação da Análise Ki67 e Definição do Tile
# ===================================================================

def simular_analise_ki67(pil_image_tile):
    """
    SIMULA a análise Ki67 em um tile de imagem real.
    
    Usa estatísticas como proxy:
    - Luminosidade Média (stats.mean) -> score_simulado (0.0 a 1.0)
    - Desvio Padrão (stats.stddev) -> num_celulas_simulado (textura/densidade)
    """
    tile_cinza = pil_image_tile.convert('L')
    stats = ImageStat.Stat(tile_cinza)
    
    # -----------------------------------------------------------------
    # Como interpretamos as estatísticas e por que esses números importam
    # -----------------------------------------------------------------
    # 1) stats.stddev[0] (desvio-padrão da luminância 8-bit [0..255])
    #    - Mede "variação de tons" dentro do tile: mais variação -> mais textura.
    #    - Em 8-bit, o pico teórico ocorre quando metade dos pixels é 0 e metade 255,
    #      dando desvio-padrão ~127.5. Na prática, cenas naturais ficam bem abaixo disso.
    #    - Interpretamos isso como um proxy de DENSIDADE/TEXTURA ("num_celulas").
    #    - Por que multiplicar por 1.5? É uma calibração simples para mapear o intervalo
    #      típico observado (~0..100) para uma escala aproximada de ~0..150 usada no
    #      restante do pipeline (visualizações e corte L*μ do GreyBox).
    #    - Observação: conscientemente não limitamos aqui para [0,150]; valores acima
    #      podem ocorrer e são tratados nas visualizações (há normalização/clamp lá).
    #
    #    PARA QUE SERVE num_celulas_simulado?
    #    - O GreyBoxFilter usa esse valor no "filtro de divisão" (Gap Filter) para
    #      decidir se o tile é esparso/instável: se num_celulas < L*μ, consideramos
    #      que o tile não tem textura suficiente e marcamos como instável.
    #    - Em outras palavras: baixa textura -> potencial anomalia (céu/água lisa).
    num_celulas_simulado = int(stats.stddev[0] * 1.5)
    
    # 2) stats.mean[0] (média de luminância 8-bit [0..255])
    #    - Mede quão claro/escuro é o tile.
    #    - Normalizamos para [0.0..1.0] dividindo por 255 para obter um "score" contínuo.
    #
    #    PARA QUE SERVE score_simulado?
    #    - É o "score verdadeiro" (s_true) do tile, que representa o valor que o
    #      modelo de análise daria (aqui simulado pela luminosidade). Esse score:
    #        * participa dos testes do GreyBox (p.ex., reconstrução s_recon), e
    #        * é somado na recursão D&C apenas se o tile for estável. No fim, a
    #          média dos scores dos tiles estáveis dá o Score Final da Imagem.
    score_simulado = stats.mean[0] / 255.0
    
    return score_simulado, num_celulas_simulado

class ImageTile:
    """Representação de um Tile de imagem."""
    def __init__(self, id_tile, pil_image_tile, x, y, width, height):
        self.id = id_tile
        self.rect = (x, y, x + width, y + height)
        (self.s_true, self.num_celulas) = simular_analise_ki67(pil_image_tile)
        
        # Atributos de estado que o filtro irá preencher
        self.instavel_ruido = False
        self.instavel_divisao = False
        self.status = "Pendente"

    def __repr__(self):
        return f"<Tile {self.id} | Score:{self.s_true:.2f} | Células:{self.num_celulas} | Status: {self.status}>"

# ===================================================================
# SEÇÃO 2: Implementação Conceitual do Grey-Box Testing
# ===================================================================

class GreyBoxFilter:
    """
    Classe para aplicar o Método Grey-Box e identificar tiles estáveis.
    Agora é usado DENTRO do processo de D&C.
    """
    def __init__(self, corte_instabilidade_ruido=0.1, L=2, mu=8, corte_instabilidade_divisao=0.1):
        self.corte_instabilidade_ruido = corte_instabilidade_ruido
        self.L = L
        self.mu = mu
        self.corte_instabilidade_divisao = corte_instabilidade_divisao
        self.limite_celulas = self.L * self.mu # Ex: 2 * 8 = 16

    def aplicar_filtro_ruido(self, tile):
        s_ruidoso = tile.s_true + random.uniform(-0.15, 0.15)
        if abs(tile.s_true - s_ruidoso) >= self.corte_instabilidade_ruido:
            tile.instavel_ruido = True
            return False
        return True

    def aplicar_filtro_divisao(self, tile):
        # O teste é baseado no número de células (Gap Filter)
        if tile.num_celulas < self.limite_celulas:
            s_recon = tile.s_true * 0.5 # Simula anomalia
        else:
            s_recon = tile.s_true * 0.95 # Simula reconstrução precisa

        if abs(tile.s_true - s_recon) >= self.corte_instabilidade_divisao:
            tile.instavel_divisao = True
            return False
        return True

    def is_tile_stable(self, tile):
        """
        Verifica um único tile em ambos os filtros.
        Esta é a "trava de segurança" do D&C.
        """
        # Reseta o estado
        tile.instavel_ruido = False
        tile.instavel_divisao = False
            
        estavel_ruido = self.aplicar_filtro_ruido(tile)
        estavel_divisao = self.aplicar_filtro_divisao(tile)
            
        if estavel_ruido and estavel_divisao:
            tile.status = "Estável"
            return True
        else:
            tile.status = "Instável"
            return False

# ===================================================================
# SEÇÃO 3: Implementação Explícita do Workflow D&C
# ===================================================================

def _load_with_openslide(imagem_path, target_max_pixels=40_000_000):
    """Carrega TIFF WSI com OpenSlide e retorna uma miniatura balanceada ao alvo de pixels."""
    osr = openslide.OpenSlide(imagem_path)
    w0, h0 = osr.level_dimensions[0]
    total = max(1, w0 * h0)
    # Escala para manter ~target_max_pixels
    from math import sqrt
    fator = max(1.0, sqrt(total / float(target_max_pixels)))
    size = (max(1, int(w0 / fator)), max(1, int(h0 / fator)))
    img = osr.get_thumbnail(size).convert('RGB')
    osr.close()
    return img


def _load_with_pillow(imagem_path, tiff_page_index=0):
    """Carrega usando Pillow, força materialização em memória e converte para RGB."""
    prev_limit = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = None  # desabilita proteção para permitir carregar gigantes
    try:
        img = Image.open(imagem_path)
        # Seleciona página em TIFF multipágina, se houver
        try:
            n_frames = getattr(img, 'n_frames', 1)
            if n_frames and n_frames > 1:
                tiff_page_index = max(0, min(tiff_page_index, n_frames - 1))
                img.seek(tiff_page_index)
        except Exception:
            pass
        # Força decodificação e faz uma cópia desacoplada do decodificador
        img.load()
        img = img.convert('RGB').copy()
        return img
    finally:
        Image.MAX_IMAGE_PIXELS = prev_limit


def _load_with_tifffile(imagem_path, target_max_pixels=40_000_000, page_index=0):
    """Carrega usando tifffile com uso de memmap e amostragem por passo para imagens enormes.
    - Se piramidal: usa o menor nível.
    - Se plano (1 página, >1GB): cria um memmap e faz downsample por fatiamento (stride) sem carregar tudo.
    Retorna um PIL.Image RGB.
    """
    with tifffile.TiffFile(imagem_path) as tf:
        series = tf.series[0]
        # Caso piramidal: usar menor nível diretamente
        if getattr(series, 'levels', None):
            # Escolhe o nível mais apropriado: o MAIOR nível cujo total de pixels <= target,
            # ou, se todos forem maiores que o alvo, usa o nível 0 e amostra por passo.
            chosen_level = None
            chosen_dims = None
            # Itera níveis do maior para o menor para encontrar o melhor <= alvo
            for lvl in series.levels:
                shp = getattr(lvl, 'shape', None)
                if shp is None:
                    try:
                        shp = lvl.asarray(out='memmap').shape
                    except Exception:
                        shp = lvl.asarray().shape
                # shp pode ser (rows, cols) ou (rows, cols, samples) ou (samples, rows, cols)
                if len(shp) == 2:
                    h, w = shp[0], shp[1]
                elif len(shp) == 3:
                    # Assume (rows, cols, samples) quando possível
                    # Se parecer (samples, rows, cols), reordena
                    if shp[0] <= 4 and shp[0] < shp[1] and shp[0] < shp[2]:
                        h, w = shp[1], shp[2]
                    else:
                        h, w = shp[0], shp[1]
                else:
                    # Redução simplificada
                    h, w = shp[-2], shp[-1]
                total = int(h) * int(w)
                if total <= target_max_pixels:
                    if chosen_level is None:
                        chosen_level = lvl
                        chosen_dims = (w, h, total)
                    else:
                        # Prefira o mais próximo do alvo (maior total)
                        if total > chosen_dims[2]:
                            chosen_level = lvl
                            chosen_dims = (w, h, total)
            if chosen_level is None:
                # Nenhum nível menor ou igual ao alvo: usa nível 0 e amostra depois
                base_lvl = series.levels[0]
                arr = base_lvl.asarray()
                h, w = arr.shape[0], arr.shape[1] if arr.ndim >= 2 else (arr.shape[-2], arr.shape[-1])
                print(f"tifffile: usando nível 0 {w}x{h} e aplicando amostragem para atingir alvo.")
            else:
                arr = chosen_level.asarray()
                print(f"tifffile: usando nível escolhido {chosen_dims[0]}x{chosen_dims[1]} (<= alvo)")
        else:
            # Caso não piramidal: usar memmap da página desejada
            # Observação: memmap evita alocar toda a imagem em RAM de uma vez
            try:
                tpage = min(max(0, page_index), len(series.pages) - 1)
                arr = tifffile.memmap(imagem_path, series=0)
                # Se multipágina simples, memmap pode ter shape (pages, H, W, C) ou (H, W, C)
                if arr.ndim == 4:
                    arr = arr[tpage]
            except Exception:
                # Fallback para carregar a página em array (pode consumir RAM)
                arr = series.pages[min(max(0, page_index), len(series.pages) - 1)].asarray()

        arr = np.asarray(arr)
        # Determina forma (H, W, C?)
        if arr.ndim == 2:
            h, w = arr.shape
            c = 1
        elif arr.ndim == 3:
            h, w, c = arr.shape[0], arr.shape[1], arr.shape[2]
        else:
            # Reduz dimensões extras se existirem
            flat = arr.reshape(arr.shape[-2], arr.shape[-1])
            h, w, c = flat.shape[0], flat.shape[1], 1
            arr = flat

        # Calcula passo para atingir aproximadamente target_max_pixels
        total = max(1, int(h) * int(w))
        if total > target_max_pixels:
            from math import sqrt, ceil
            step = max(1, int(ceil(sqrt(total / float(target_max_pixels)))))
        else:
            step = 1

        # Aplica amostragem por passo (downsample por fatiamento)
        if c == 1:
            arr_ds = arr[::step, ::step]
        else:
            arr_ds = arr[::step, ::step, :]

        # Normaliza para 8-bit se necessário
        if arr_ds.dtype != np.uint8:
            a_min = float(arr_ds.min())
            a_max = float(arr_ds.max())
            if a_max <= a_min + 1e-9:
                arr_ds = np.zeros_like(arr_ds, dtype=np.uint8)
            else:
                arr_ds = (255.0 * (arr_ds.astype(np.float64) - a_min) / (a_max - a_min)).astype(np.uint8)

        # Constrói PIL Image
        if c == 1:
            img = Image.fromarray(arr_ds, mode='L')
            img = img.convert('RGB')
        elif c >= 3:
            # Se tiver 4 canais, descarta alfa para simplificar
            if arr_ds.shape[2] > 3:
                arr_ds = arr_ds[:, :, :3]
            img = Image.fromarray(arr_ds, mode='RGB')
        else:
            # Canais inesperados -> converte para L
            img = Image.fromarray(arr_ds[:, :, 0], mode='L').convert('RGB')

        new_w, new_h = img.size
        print(f"tifffile: imagem amostrada {w}x{h} -> {new_w}x{new_h} (passo={step}).")
        return img


def _load_image_general(imagem_path, tiff_page_index=0, target_max_pixels=40_000_000):
    ext = os.path.splitext(imagem_path)[1].lower()
    # Se for TIFF e tivermos OpenSlide, preferimos OpenSlide para WSI
    if ext in ('.tif', '.tiff') and HAS_OPENSLIDE:
        try:
            print("Usando OpenSlide para carregar TIFF...")
            img = _load_with_openslide(imagem_path, target_max_pixels)
            return img
        except Exception as e:
            print(f"OpenSlide falhou ({e}). Fazendo fallback para Pillow...")
            # continua abaixo para Pillow
    # Se for TIFF sem OpenSlide, tente tifffile primeiro (bom para BigTIFF/WSI)
    if ext in ('.tif', '.tiff') and not HAS_OPENSLIDE and HAS_TIFFFILE:
        try:
            print("Usando tifffile para carregar TIFF...")
            return _load_with_tifffile(imagem_path, target_max_pixels, page_index=tiff_page_index)
        except Exception as e:
            print(f"tifffile falhou ({e}). Fazendo fallback para Pillow...")

    # Pillow geral (inclui TIFF sem OpenSlide/tifffile)
    try:
        img = Image.open(imagem_path)
        # Seleciona página em TIFF multipágina, se houver
        try:
            n_frames = getattr(img, 'n_frames', 1)
            if n_frames and n_frames > 1:
                tiff_page_index = max(0, min(tiff_page_index, n_frames - 1))
                img.seek(tiff_page_index)
        except Exception:
            pass
        # Tenta carregar normalmente
        img.load()
        img = img.convert('RGB').copy()
    except Image.DecompressionBombError:
        print("Aviso: imagem muito grande. Recarregando com Pillow (MAX_IMAGE_PIXELS=None)...")
        img = _load_with_pillow(imagem_path, tiff_page_index)
    except Exception as e:
        print(f"Erro ao abrir com Pillow: {e}. Tentando fallback robusto...")
        try:
            img = _load_with_pillow(imagem_path, tiff_page_index)
        except Exception as e2:
            # Último recurso: gera instrução clara ao usuário
            print(
                "Falha ao carregar a imagem com Pillow. Para TIFFs gigantes/WSI, instale uma destas opções:\n"
                " - openslide + openslide-python (recomendado)\n"
                " - tifffile + numpy (fallback)\n"
                "Depois execute novamente."
            )
            raise e2

    # Downscale se ainda exceder muito o alvo de pixels
    w, h = img.size
    total = w * h
    if total > target_max_pixels:
        from math import sqrt
        fator = sqrt(total / float(target_max_pixels))
        new_w = max(1, int(w / fator))
        new_h = max(1, int(h / fator))
        img = img.resize((new_w, new_h), Image.BILINEAR)
        print(f"Imagem redimensionada de {w}x{h} para {new_w}x{new_h} (~{int(target_max_pixels/1e6)}MP alvo).")
    return img


def criar_tiles_de_imagem(imagem_path, tile_size, tiff_page_index=0, target_max_pixels=40_000_000):
    """
    FASE 1: DIVIDIR (Divide Step) - Nível Superior
    
    Quebra o problema (WSI) em uma lista de subproblemas (tiles).
    """
    # Carrega a imagem de forma robusta (Pillow/OpenSlide) e já normaliza para RGB
    if not os.path.exists(imagem_path):
        print(f"Erro: Imagem '{imagem_path}' não encontrada.")
        return None, None
    base_img = _load_image_general(imagem_path, tiff_page_index=tiff_page_index, target_max_pixels=target_max_pixels)
        
    width, height = base_img.size
    # (Se necessário, _load_image_general já aplicou downscale)
    tiles_wsi = []
    
    for y in range(0, height, tile_size):
        for x in range(0, width, tile_size):
            box = (x, y, min(x + tile_size, width), min(y + tile_size, height))
            tile_img = base_img.crop(box)
            
            # Se a imagem inteira é menor que o tile, mantenha este único tile (0,0)
            if not (width <= tile_size and height <= tile_size and x == 0 and y == 0):
                # Caso geral: descarte apenas "rebarbas" muito pequenas nas bordas
                if tile_img.width < tile_size / 4 or tile_img.height < tile_size / 4:
                    continue

            id_tile = f"tile_at_{x}_{y}"
            tile_obj = ImageTile(id_tile, tile_img, x, y, tile_img.width, tile_img.height)
            tiles_wsi.append(tile_obj)
            
    print(f"FASE 1 (DIVIDIR): Imagem dividida em {len(tiles_wsi)} subproblemas (tiles).")
    return tiles_wsi, base_img


def conquistar_tiles_recursivo(lista_tiles, grey_box_filter):
    """
    FASE 2: CONQUISTAR (Conquer Step) - Recursivo
    
    Aplica o D&C para processar a lista de subproblemas.
    Retorna (score_total_parcial, contagem_estavel_parcial)
    """
    
    # Caso degenerado: lista vazia pode ocorrer se nenhum tile foi gerado
    # (por exemplo, quando o tile é muito grande e a imagem é pequena).
    # Evita recursão infinita quando len==0.
    if len(lista_tiles) == 0:
        return (0, 0)
    
    # -------------------------------------------------
    # CASO BASE: O problema é pequeno o suficiente (1 tile)
    # -------------------------------------------------
    if len(lista_tiles) == 1:
        tile = lista_tiles[0]
        
        # Aqui entra o Grey-Box Filter:
        # Resolvemos o caso base SÓ SE for estável.
        if grey_box_filter.is_tile_stable(tile):
            # Problema resolvido, retorna o score
            return (tile.s_true, 1)
        else:
            # ANOMALIA: O tile é instável (esparso ou ruidoso).
            # O ignoramos para não corromper o resultado final.
            return (0, 0) # Retorna score 0, contagem 0
            
    # -------------------------------------------------
    # CASO RECURSIVO: O problema é grande (lista de tiles)
    # -------------------------------------------------
    
    # 1. Dividir (a lista de problemas)
    ponto_medio = len(lista_tiles) // 2
    subproblema_1 = lista_tiles[:ponto_medio]
    subproblema_2 = lista_tiles[ponto_medio:]
    
    # 2. Conquistar (chamar recursivamente - simulando processamento paralelo)
    # (Em um sistema real, isso seria em threads ou workers separados)
    (score_parcial_1, contagem_1) = conquistar_tiles_recursivo(subproblema_1, grey_box_filter)
    (score_parcial_2, contagem_2) = conquistar_tiles_recursivo(subproblema_2, grey_box_filter)

    # 3. Combinar (os resultados parciais da recursão)
    score_total = score_parcial_1 + score_parcial_2
    contagem_total = contagem_1 + contagem_2
    
    return (score_total, contagem_total)


# ===================================================================
# SEÇÃO 4: Funções de Visualização Didática
# (Sem alterações, apenas usadas no final)
# ===================================================================

def criar_visualizacao_grid(base_img, tiles_wsi):
    img_visual = base_img.copy()
    draw = ImageDraw.Draw(img_visual)
    for tile in tiles_wsi:
        draw.rectangle(tile.rect, outline=(255, 255, 255, 100), width=2)
    return img_visual

def criar_visualizacao_heatmap(base_img, tiles_wsi, mode='celulas'):
    img_visual = base_img.convert("RGBA")
    overlay = Image.new("RGBA", img_visual.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    max_cel = 150 if mode == 'celulas' else 1.0
    min_cel = 0.0

    for tile in tiles_wsi:
        val = tile.num_celulas if mode == 'celulas' else tile.s_true
        norm_val = int(((val - min_cel) / (max_cel - min_cel)) * 255)
        norm_val = max(0, min(255, norm_val))
        color = (0, norm_val, 0, 150) if mode == 'celulas' else (0, 0, norm_val, 150)
        draw.rectangle(tile.rect, fill=color)
    return Image.alpha_composite(img_visual, overlay).convert("RGB")

def criar_visualizacao_filtro(base_img, tiles_wsi, filter_type='ruido'):
    img_visual = base_img.convert("RGBA")
    overlay = Image.new("RGBA", img_visual.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    alpha = 150
    for tile in tiles_wsi:
        if filter_type == 'ruido' and tile.instavel_ruido:
            draw.rectangle(tile.rect, fill=(255, 0, 0, alpha))
        elif filter_type == 'divisao' and tile.instavel_divisao:
            draw.rectangle(tile.rect, fill=(255, 0, 150, alpha))
    return Image.alpha_composite(img_visual, overlay).convert("RGB")

def criar_visualizacao_final(base_img, tiles_estaveis, tiles_instaveis):
    img_visual = base_img.convert("RGBA")
    overlay = Image.new("RGBA", img_visual.size, (255, 255, 255, 0))
    draw = ImageDraw.Draw(overlay)
    outline_width, alpha = 3, 80 
    for tile in tiles_estaveis:
        draw.rectangle(tile.rect, outline=(0, 255, 0, 200), fill=(0, 255, 0, alpha), width=outline_width)
    for (tile, r, d) in tiles_instaveis:
        draw.rectangle(tile.rect, outline=(255, 0, 0, 200), fill=(255, 0, 0, alpha), width=outline_width)
    return Image.alpha_composite(img_visual, overlay).convert("RGB")

# ===================================================================
# SEÇÃO 5: Orquestração e Execução (MAIN)
# ===================================================================

def main():
    # --- 0. Argumentos de linha de comando (ajustes rápidos) ---
    parser = argparse.ArgumentParser(description="Simulação D&C com Grey-Box para análise de imagem")
    parser.add_argument("--image", dest="image", default=None, help="Caminho da imagem de entrada (.jpg/.png/.tif/.tiff)")
    parser.add_argument("--page", dest="page", type=int, default=None, help="Página (frame) para TIFF multipágina (default definido no código)")
    parser.add_argument("--tile", dest="tile", type=int, default=None, help="Tamanho do tile em pixels (default definido no código)")
    parser.add_argument("--max-pixels", dest="max_pixels", type=int, default=None, help="Alvo máximo de pixels para downsample (ex.: 150000000 para ~150MP)")
    args = parser.parse_args()
    # --- 1. Configuração ---
    NOME_IMAGEM_ENTRADA = "imagem.jpg" # <--- COLOQUE SUA IMAGEM AQUI (aceita .jpg/.png/.tif/.tiff)
    TIFF_PAGE_INDEX = 0                 # Se usar TIFF multipágina, escolha qual página carregar
    TAMANHO_TILE = 512                  # Tamanho do tile (em pixels) - mais amigável a imagens grandes
    TARGET_MAX_PIXELS = 40_000_000      # Alvo de pixels para overview/downsample

    # Sobrescreve por argumentos, se fornecidos
    if args.image:
        NOME_IMAGEM_ENTRADA = args.image
    if args.page is not None:
        TIFF_PAGE_INDEX = args.page
    if args.tile is not None:
        TAMANHO_TILE = max(16, args.tile)
    if args.max_pixels is not None:
        TARGET_MAX_PIXELS = max(1_000_000, args.max_pixels)
    OUTPUT_DIR = "simulacao_didatica_etapas"

    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)
    os.makedirs(OUTPUT_DIR)

    print(f"Iniciando simulação D&C. Saída em '{OUTPUT_DIR}/'")
    print(f"Config: image={NOME_IMAGEM_ENTRADA}, page={TIFF_PAGE_INDEX}, tile={TAMANHO_TILE}, max_pixels={TARGET_MAX_PIXELS}")

    # --- 2. Workflow Explícito de Divisão e Conquista ---
    
    # FASE 1: DIVIDIR
    # O problema (imagem) é dividido em uma lista de subproblemas (tiles).
    tiles_wsi, base_img = criar_tiles_de_imagem(
        NOME_IMAGEM_ENTRADA,
        TAMANHO_TILE,
        tiff_page_index=TIFF_PAGE_INDEX,
        target_max_pixels=TARGET_MAX_PIXELS,
    )
    if not base_img:
        return
    
    # FASE 2: CONQUISTAR
    # Os subproblemas são resolvidos recursivamente.
    # O Grey-Box Filter atua *dentro* do caso base desta recursão.
    print(f"FASE 2 (CONQUISTAR): Iniciando D&C recursivo com Grey-Box Filter...")
    grey_box_filter = GreyBoxFilter(L=2, mu=8) 
    
    # A função recursiva é chamada. Ela processa todos os tiles
    # e preenche seus atributos de 'status' como efeito colateral.
    (score_total_estavel, contagem_estavel) = conquistar_tiles_recursivo(tiles_wsi, grey_box_filter)
    
    print(f"... Conquista concluída.")
    
    # FASE 3: COMBINAR
    # O resultado final é calculado a partir dos resultados parciais.
    print(f"FASE 3 (COMBINAR): Calculando resultado final...")
    
    if contagem_estavel > 0:
        score_final_da_imagem = score_total_estavel / contagem_estavel
    else:
        score_final_da_imagem = 0
        
    contagem_instavel = len(tiles_wsi) - contagem_estavel

    print("\n--- RESULTADO FINAL DA ANÁLISE D&C ---")
    print(f"Score Final da Imagem (Média): {score_final_da_imagem:.4f}")
    print(f"Tiles Estáveis (Processados):   {contagem_estavel}")
    print(f"Tiles Instáveis (Ignorados):  {contagem_instavel}")
    print("------------------------------------------\n")

    # --- 3. Geração das Imagens Didáticas ---
    # (Usamos os dados de 'status' preenchidos durante a Fase 2)

    print("Iniciando geração de imagens didáticas...")

    # Separa as listas para as funções de visualização
    tiles_estaveis_vis = []
    tiles_instaveis_vis = []
    for tile in tiles_wsi:
        if tile.status == "Estável":
            tiles_estaveis_vis.append(tile)
        else:
            tiles_instaveis_vis.append((tile, tile.instavel_ruido, tile.instavel_divisao))

    # Etapa 1: Original
    base_img.save(os.path.join(OUTPUT_DIR, "01_original.png"))

    # Etapa 2: Grid (visualiza a "Divisão")
    img_etapa2 = criar_visualizacao_grid(base_img, tiles_wsi)
    img_etapa2.save(os.path.join(OUTPUT_DIR, "02_divisao_grid.png"))
    
    # Etapa 3: Heatmaps (visualiza a "Análise")
    img_etapa3a = criar_visualizacao_heatmap(base_img, tiles_wsi, mode='celulas')
    img_etapa3a.save(os.path.join(OUTPUT_DIR, "03a_heatmap_celulas.png"))
    img_etapa3b = criar_visualizacao_heatmap(base_img, tiles_wsi, mode='score')
    img_etapa3b.save(os.path.join(OUTPUT_DIR, "03b_heatmap_score.png"))

    # Etapa 4 e 5: Filtros (visualiza a "Filtragem" do caso base)
    img_etapa4 = criar_visualizacao_filtro(base_img, tiles_wsi, filter_type='ruido')
    img_etapa4.save(os.path.join(OUTPUT_DIR, "04_filtro_ruido.png"))
    img_etapa5 = criar_visualizacao_filtro(base_img, tiles_wsi, filter_type='divisao')
    img_etapa5.save(os.path.join(OUTPUT_DIR, "05_filtro_divisao.png"))

    # Etapa 6: Final (visualiza o resultado da "Combinação")
    img_etapa6 = criar_visualizacao_final(base_img, tiles_estaveis_vis, tiles_instaveis_vis)
    img_etapa6.save(os.path.join(OUTPUT_DIR, "06_resultado_final.png"))

    print(f"Concluído! Verifique as 6 imagens na pasta '{OUTPUT_DIR}'.")
    
    try:
        img_etapa6.show(title="Resultado Final da Simulação")
    except Exception as e:
        print(f"Não foi possível abrir a imagem automaticamente.")

if __name__ == "__main__":
    main()